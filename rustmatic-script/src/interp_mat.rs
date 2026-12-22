//! Conversion between interpreter values and MATLAB Level 5 MAT-file values.

use super::{CMatrix, CellArray, Matrix, RResult, ScriptError, StructArray, Value};
use matio_rs::pure::{self, Data};

fn failure(operation: &str, name: &str, message: impl std::fmt::Display) -> ScriptError {
    ScriptError::runtime(format!("{operation}: MAT variable '{name}': {message}"))
}

fn dimensions(dims: &[usize], name: &str) -> RResult<(usize, usize)> {
    if dims.len() < 2 || dims[2..].iter().any(|&d| d != 1) {
        return Err(failure("load", name, "N-D arrays are not supported"));
    }
    Ok((dims[0], dims[1]))
}

fn data_as_f64(data: &Data) -> Vec<f64> {
    macro_rules! convert {
        ($v:expr) => {
            $v.iter().map(|&x| x as f64).collect()
        };
    }
    match data {
        Data::Double(v) => v.clone(),
        Data::Single(v) => convert!(v),
        Data::Int8(v) => convert!(v),
        Data::UInt8(v) => convert!(v),
        Data::Int16(v) => convert!(v),
        Data::UInt16(v) => convert!(v),
        Data::Int32(v) => convert!(v),
        Data::UInt32(v) => convert!(v),
        Data::Int64(v) => convert!(v),
        Data::UInt64(v) => convert!(v),
    }
}

fn matrix(data: &Data, rows: usize, cols: usize) -> Matrix {
    let values = data_as_f64(data);
    Matrix::from_shape_fn((rows, cols), |(r, c)| values[c * rows + r])
}

pub(super) fn from_mat(value: &pure::Value, name: &str) -> RResult<Value> {
    let (rows, cols) = dimensions(value.dims(), name)?;
    Ok(match value {
        pure::Value::Numeric(n) => {
            let re = matrix(n.real(), rows, cols);
            match n.imag() {
                Some(im) => Value::from_complex(CMatrix {
                    re,
                    im: matrix(im, rows, cols),
                }),
                None => Value::Num(re),
            }
        }
        pure::Value::Char(c) => {
            let strings = c.rows().map_err(|e| failure("load", name, e))?;
            if rows <= 1 {
                Value::Str(strings.into_iter().next().unwrap_or_default())
            } else {
                Value::Cell(CellArray::column(
                    strings.into_iter().map(Value::Str).collect(),
                ))
            }
        }
        pure::Value::Cell(c) => Value::Cell(CellArray {
            rows,
            cols,
            data: c
                .cells()
                .iter()
                .map(|v| from_mat(v, name))
                .collect::<RResult<_>>()?,
        }),
        pure::Value::Struct(s) => {
            let fields = s.fields().to_vec();
            let mut elems = Vec::with_capacity(rows * cols);
            for i in 0..rows * cols {
                let mut elem = Vec::with_capacity(fields.len());
                for field in &fields {
                    let v = s
                        .get(i, field)
                        .ok_or_else(|| failure("load", name, "missing structure field"))?;
                    elem.push(from_mat(v, name)?);
                }
                elems.push(elem);
            }
            Value::Struct(StructArray {
                rows,
                cols,
                fields,
                elems,
            })
        }
        _ => {
            return Err(failure(
                "load",
                name,
                format!("unsupported MATLAB class {:?}", value.class()),
            ));
        }
    })
}

fn column_major(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

pub(super) fn to_mat(value: &Value, name: &str) -> RResult<pure::Value> {
    let convert_error = |e| failure("save", name, e);
    Ok(match value {
        Value::Num(m) => pure::Numeric::new(vec![m.nrows(), m.ncols()], column_major(m))
            .map_err(convert_error)?
            .into(),
        Value::Cx(c) => pure::Numeric::complex(
            vec![c.re.nrows(), c.re.ncols()],
            column_major(&c.re),
            column_major(&c.im),
        )
        .map_err(convert_error)?
        .into(),
        Value::Str(s) => pure::Char::new(s).into(),
        Value::Cell(c) => pure::Cell::new(
            vec![c.rows, c.cols],
            c.data
                .iter()
                .map(|v| to_mat(v, name))
                .collect::<RResult<_>>()?,
        )
        .map_err(convert_error)?
        .into(),
        Value::Struct(s) => pure::Struct::array(
            vec![s.rows, s.cols],
            s.fields.clone(),
            s.elems
                .iter()
                .flatten()
                .map(|v| to_mat(v, name))
                .collect::<RResult<_>>()?,
        )
        .map_err(convert_error)?
        .into(),
        Value::Func(_) => return Err(failure("save", name, "function handles are not supported")),
    })
}
