use crate::Result;
use arrow::array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use arrow::buffer::{NullBuffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::parquet::arrow::ArrowWriter;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

pub const ROWS: usize = 10_000_000;
pub const BATCH: usize = 8192;

pub fn random(row: usize, column: u64) -> u64 {
    let mut z = (row as u64).wrapping_add(column.wrapping_mul(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub fn unit(row: usize, column: u64) -> f64 {
    (random(row, column) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

pub fn batch(
    start: usize,
    len: usize,
    columns: &[(&str, DataType)],
    value: impl Fn(usize, usize) -> u64,
) -> RecordBatch {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(name, ty)| Field::new(*name, ty.clone(), false))
            .collect::<Vec<_>>(),
    ));
    let arrays = columns
        .iter()
        .enumerate()
        .map(|(i, (_, ty))| {
            let values = (start..start + len)
                .map(|r| value(r, i))
                .collect::<Vec<_>>();
            let buffer = arrow::buffer::Buffer::from_vec(values);
            match ty {
                DataType::Float64 => {
                    Arc::new(Float64Array::new(ScalarBuffer::new(buffer, 0, len), None)) as ArrayRef
                }
                DataType::Int64 => {
                    Arc::new(Int64Array::new(ScalarBuffer::new(buffer, 0, len), None))
                }
                _ => unreachable!(),
            }
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(schema, arrays).unwrap()
}

pub fn floats(len: usize) -> RecordBatch {
    let cols = ["a", "b", "c", "d"].map(|name| (name, DataType::Float64));
    batch(0, len, &cols, |r, i| {
        (0.5 + unit(r, i as u64 + 1)).to_bits()
    })
}

pub fn dirty(rows: usize, density: u64, offset: usize) -> RecordBatch {
    let n = rows + offset;
    let columns = ["a", "b", "c", "d", "flag_a", "flag_b", "flag_c"];
    let mut arrays = Vec::new();
    for (i, &name) in columns.iter().enumerate() {
        let valid = if density == 0 {
            None
        } else {
            Some(NullBuffer::from(
                (0..n)
                    .map(|r| random(r, 100 + i as u64) % 100 >= density)
                    .collect::<Vec<_>>(),
            ))
        };
        let bits = (0..n)
            .map(|r| {
                if i < 4 {
                    if i == 3 {
                        match r % 101 {
                            1 => return 0.0f64.to_bits(),
                            2 => return (-0.0f64).to_bits(),
                            3 => return f64::NAN.to_bits(),
                            _ => {}
                        }
                    }
                    return (unit(r, i as u64 + 1) * 20.0 - 10.0).to_bits();
                }
                match r % 113 {
                    1 => i64::MAX as u64,
                    2 => i64::MIN as u64,
                    _ => ((random(r, i as u64) % 120) as i64 - 20) as u64,
                }
            })
            .collect::<Vec<_>>();
        let buffer = arrow::buffer::Buffer::from_vec(bits);
        let array: ArrayRef = if i < 4 {
            Arc::new(Float64Array::new(ScalarBuffer::new(buffer, 0, n), valid))
        } else {
            Arc::new(Int64Array::new(ScalarBuffer::new(buffer, 0, n), valid))
        };
        arrays.push((name, array));
    }
    RecordBatch::try_from_iter(arrays)
        .unwrap()
        .slice(offset, rows)
}

pub fn lineitem(start: usize, len: usize) -> RecordBatch {
    use DataType::{Float64 as F, Int64 as I};
    let columns = [
        ("l_shipdate", I),
        ("l_discount", F),
        ("l_quantity", F),
        ("l_extendedprice", F),
        ("l_tax", F),
        ("l_returnflag", I),
        ("l_linestatus", I),
        ("l_partkey", I),
    ];
    batch(start, len, &columns, |r, i| {
        let x = random(r, i as u64 + 1);
        match i {
            0 => 8035 + x % 2557,
            1 => ((x % 11) as f64 / 100.0).to_bits(),
            2 => ((1 + x % 50) as f64).to_bits(),
            3 => ((1000 + x % 99001) as f64).to_bits(),
            4 => ((x % 9) as f64 / 100.0).to_bits(),
            5 => x % 3,
            6 => x % 2,
            7 => x % 100_000,
            _ => unreachable!(),
        }
    })
}

pub fn batches(rows: usize, make: impl Fn(usize, usize) -> RecordBatch) -> Vec<RecordBatch> {
    (0..rows)
        .step_by(BATCH)
        .map(|start| make(start, BATCH.min(rows - start)))
        .collect()
}

pub fn partitions(batches: &[RecordBatch], threads: usize) -> Vec<Vec<RecordBatch>> {
    let mut partitions = vec![Vec::new(); threads];
    for (i, batch) in batches.iter().enumerate() {
        partitions[i % threads].push(batch.clone());
    }
    partitions
}

pub fn table(batches: &[RecordBatch], threads: usize) -> Result<Arc<MemTable>> {
    Ok(Arc::new(MemTable::try_new(
        batches[0].schema(),
        partitions(batches, threads),
    )?))
}

pub fn export(path: &Path, batches: &[RecordBatch]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let mut writer = ArrowWriter::try_new(File::create(path)?, batches[0].schema(), None)?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(())
}

pub fn col_f(batch: &RecordBatch, i: usize) -> &Float64Array {
    batch.column(i).as_any().downcast_ref().unwrap()
}

pub fn col_i(batch: &RecordBatch, i: usize) -> &Int64Array {
    batch.column(i).as_any().downcast_ref().unwrap()
}
