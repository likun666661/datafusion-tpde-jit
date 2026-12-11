use arrow::array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, RecordBatchOptions,
    UInt64Array,
};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow::compute::cast;
use arrow::datatypes::{DataType, SchemaRef};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::EmissionType;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties};
use futures::{StreamExt, TryStreamExt};
use std::fmt;
use std::sync::Arc;
use tpde_aarch64::ir::{AggregateKind, Type};
use tpde_aarch64::{AggregateTable, CompiledKernel, Input, InputValues, KernelOutput};

pub(crate) fn native_error(error: tpde_aarch64::Error) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

#[derive(Debug)]
pub(crate) struct Kernels {
    pub fast: CompiledKernel,
    pub nullable: Option<CompiledKernel>,
    pub inputs: Vec<Option<Type>>,
}

impl Kernels {
    fn kernel(&self, inputs: &[Input<'_>]) -> &CompiledKernel {
        if inputs.iter().any(|d| d.validity.is_some()) {
            self.nullable.as_ref().unwrap_or(&self.fast)
        } else {
            &self.fast
        }
    }

    fn apply<T>(
        &self,
        batch: &RecordBatch,
        run: impl FnOnce(&[Input<'_>], usize) -> Result<T>,
    ) -> Result<T> {
        let mut stack = [const { None }; STACK_INPUTS];
        let mut heap;
        let casts = if self.inputs.len() <= STACK_INPUTS {
            &mut stack[..self.inputs.len()]
        } else {
            heap = vec![None; self.inputs.len()];
            &mut heap
        };
        for (i, (ty, converted)) in self.inputs.iter().zip(casts.iter_mut()).enumerate() {
            if *ty == Some(Type::I64) && batch.column(i).data_type() != &DataType::Int64 {
                *converted = Some(cast(batch.column(i), &DataType::Int64)?);
            }
        }
        let active = self
            .inputs
            .iter()
            .zip(casts)
            .enumerate()
            .map(|(i, (ty, converted))| {
                ty.map(|_| {
                    converted
                        .as_deref()
                        .unwrap_or_else(|| batch.column(i).as_ref())
                })
            });
        with_inputs(self.inputs.len(), active, true, |inputs| {
            run(inputs, batch.num_rows())
        })
    }
}

const STACK_INPUTS: usize = 16;

fn with_inputs<'a, T>(
    len: usize,
    arrays: impl Iterator<Item = Option<&'a dyn Array>>,
    require_physical_type: bool,
    run: impl FnOnce(&[Input<'a>]) -> Result<T>,
) -> Result<T> {
    let empty = Input {
        values: InputValues::I64(&[]),
        validity: None,
    };
    let mut stack = [empty; STACK_INPUTS];
    let mut heap;
    let inputs = if len <= STACK_INPUTS {
        &mut stack[..len]
    } else {
        heap = vec![empty; len];
        &mut heap
    };
    for (input, array) in inputs.iter_mut().zip(arrays) {
        let Some(array) = array else { continue };
        let values = if let Some(column) = array.as_any().downcast_ref::<Int64Array>() {
            InputValues::I64(column.values())
        } else if let Some(column) = array.as_any().downcast_ref::<Float64Array>() {
            InputValues::F64(column.values())
        } else if let Some(column) = array.as_any().downcast_ref::<BooleanArray>() {
            InputValues::Bool {
                bytes: column.values().values(),
                offset: column.values().offset(),
            }
        } else if require_physical_type {
            return Err(DataFusionError::Internal(format!(
                "invalid JIT input type {}",
                array.data_type()
            )));
        } else {
            InputValues::I64(&[])
        };
        let validity = array
            .nulls()
            .filter(|n| n.null_count() != 0)
            .map(|n| (n.validity(), n.offset()));
        *input = Input { values, validity };
    }
    run(inputs)
}

/// Execute a compiled row kernel directly over Arrow buffers.
pub fn project_batch(
    kernel: &CompiledKernel,
    batch: &RecordBatch,
    schema: SchemaRef,
) -> Result<RecordBatch> {
    let arrays = batch.columns().iter().map(|a| Some(a.as_ref()));
    with_inputs(batch.num_columns(), arrays, false, |inputs| {
        let output = kernel
            .project(inputs, batch.num_rows())
            .map_err(native_error)?;
        output_batch(output, schema)
    })
}

fn output_batch(output: KernelOutput, schema: SchemaRef) -> Result<RecordBatch> {
    let columns = output
        .values
        .into_iter()
        .zip(output.validity)
        .zip(schema.fields())
        .map(|((values, validity), field)| {
            let nulls = validity.map(|bits| {
                NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(bits), 0, output.len))
            });
            let array: ArrayRef = match field.data_type() {
                DataType::Boolean => Arc::new(BooleanArray::new(
                    BooleanBuffer::collect_bool(output.len, |i| values[i] != 0),
                    nulls,
                )),
                DataType::Int64 => Arc::new(Int64Array::new(
                    ScalarBuffer::new(Buffer::from_vec(values), 0, output.len),
                    nulls,
                )),
                DataType::Float64 => Arc::new(Float64Array::new(
                    ScalarBuffer::new(Buffer::from_vec(values), 0, output.len),
                    nulls,
                )),
                dt @ DataType::Dictionary(_, _) => {
                    let src = Int64Array::new(
                        ScalarBuffer::new(Buffer::from_vec(values), 0, output.len),
                        nulls,
                    );
                    cast(&src, dt)?
                }
                dt => {
                    return Err(DataFusionError::Internal(format!(
                        "invalid JIT output type {dt}"
                    )));
                }
            };
            Ok(array)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(output.len)),
    )?)
}

#[derive(Debug)]
pub struct ProjectionPlan<const FILTER: bool> {
    input: Arc<dyn ExecutionPlan>,
    props: Arc<PlanProperties>,
    kernels: Arc<Kernels>,
}

pub type JitProjectionExec = ProjectionPlan<false>;
pub type JitFilterProjectExec = ProjectionPlan<true>;

impl<const FILTER: bool> ProjectionPlan<FILTER> {
    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        props: Arc<PlanProperties>,
        kernels: Arc<Kernels>,
    ) -> Self {
        Self {
            input,
            props,
            kernels,
        }
    }
}

impl<const FILTER: bool> DisplayAs for ProjectionPlan<FILTER> {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {:?}",
            self.name(),
            self.kernels.fast.stats().effective_mode
        )
    }
}

impl<const FILTER: bool> ExecutionPlan for ProjectionPlan<FILTER> {
    fn name(&self) -> &str {
        if FILTER {
            "JitFilterProjectExec"
        } else {
            "JitProjectionExec"
        }
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = <[_; 1]>::try_from(children)
            .map_err(|_| DataFusionError::Internal("JIT projection needs one child".into()))?;
        if input.schema() != self.input.schema() {
            return Err(DataFusionError::Internal(
                "JIT projection child schema changed".into(),
            ));
        }
        Ok(Arc::new(Self::new(
            input,
            Arc::clone(&self.props),
            Arc::clone(&self.kernels),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let stream = self.input.execute(partition, context)?;
        let schema = self.schema();
        let result_schema = Arc::clone(&schema);
        let kernels = Arc::clone(&self.kernels);
        let stream = stream
            .map_ok(move |batch| {
                kernels.apply(&batch, |inputs, len| {
                    let kernel = kernels.kernel(inputs);
                    let output = kernel.project(inputs, len).map_err(native_error)?;
                    output_batch(output, Arc::clone(&result_schema))
                })
            })
            .map(|result| result.and_then(std::convert::identity));
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AggregateOutput {
    pub keys: usize,
    pub aggregates: Vec<(AggregateKind, Type)>,
    pub partial: bool,
}

#[derive(Debug)]
pub struct JitFusedFilterAggExec {
    input: Arc<dyn ExecutionPlan>,
    props: Arc<PlanProperties>,
    kernels: Arc<Kernels>,
    output: AggregateOutput,
}

impl JitFusedFilterAggExec {
    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        props: Arc<PlanProperties>,
        kernels: Arc<Kernels>,
        output: AggregateOutput,
    ) -> Self {
        let props = Arc::new((*props).clone().with_emission_type(EmissionType::Final));
        Self {
            input,
            props,
            kernels,
            output,
        }
    }
}

impl DisplayAs for JitFusedFilterAggExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: mode={:?}, state={}, keys={}",
            self.name(),
            self.kernels.fast.stats().effective_mode,
            if self.output.partial {
                "Partial"
            } else {
                "Single"
            },
            self.output.keys
        )
    }
}

impl ExecutionPlan for JitFusedFilterAggExec {
    fn name(&self) -> &str {
        "JitFusedFilterAggExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input] = <[_; 1]>::try_from(children)
            .map_err(|_| DataFusionError::Internal("JIT aggregate needs one child".into()))?;
        if input.schema() != self.input.schema() {
            return Err(DataFusionError::Internal(
                "JIT aggregate child schema changed".into(),
            ));
        }
        Ok(Arc::new(Self::new(
            input,
            Arc::clone(&self.props),
            Arc::clone(&self.kernels),
            self.output.clone(),
        )))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let mut stream = self.input.execute(partition, context)?;
        let schema = self.schema();
        let result_schema = Arc::clone(&schema);
        let kernels = Arc::clone(&self.kernels);
        let output = self.output.clone();
        let batches = futures::stream::once(async move {
            let mut state = kernels.fast.aggregate_table().map_err(native_error)?;
            let mut kernel = &kernels.fast;
            while let Some(batch) = stream.try_next().await? {
                kernels.apply(&batch, |inputs, len| {
                    // Once nullable state has been merged, keep its per-aggregate counts.
                    if std::ptr::eq(kernel, &kernels.fast) {
                        kernel = kernels.kernel(inputs);
                    }
                    kernel
                        .aggregate(inputs, len, &mut state)
                        .map_err(native_error)
                })?;
            }
            aggregate_batch(&state, &output, result_schema)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}

fn aggregate_batch(
    table: &AggregateTable,
    output: &AggregateOutput,
    schema: SchemaRef,
) -> Result<RecordBatch> {
    let rows: Vec<_> = table.rows().collect();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for key in 0..output.keys {
        let array = Int64Array::from_iter(rows.iter().map(|s| table.key(s, key)));
        let ty = schema.field(key).data_type();
        columns.push(if ty == &DataType::Int64 {
            Arc::new(array)
        } else {
            cast(&array, ty)?
        });
    }
    for (i, &(kind, ty)) in output.aggregates.iter().enumerate() {
        if kind == AggregateKind::Count {
            columns.push(Arc::new(Int64Array::from_iter_values(
                rows.iter().map(|s| table.aggregate_state(s, i).0 as i64),
            )));
            continue;
        }
        if kind == AggregateKind::Avg && output.partial {
            columns.push(Arc::new(UInt64Array::from_iter(rows.iter().map(|s| {
                let (count, _) = table.aggregate_state(s, i);
                (count != 0).then_some(count)
            }))));
        }
        if ty == Type::F64 {
            columns.push(Arc::new(Float64Array::from_iter(rows.iter().map(|s| {
                let (count, bits) = table.aggregate_state(s, i);
                (count != 0).then(|| {
                    let result = f64::from_bits(bits);
                    if kind == AggregateKind::Avg && !output.partial {
                        result / count as f64
                    } else {
                        result
                    }
                })
            }))));
        } else {
            columns.push(Arc::new(Int64Array::from_iter(rows.iter().map(|s| {
                let (count, bits) = table.aggregate_state(s, i);
                (count != 0).then_some(bits as i64)
            }))));
        }
    }
    Ok(RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(rows.len())),
    )?)
}
