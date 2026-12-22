//! The network, from an ONNX export (`python -m clew.export`), behind
//! [`Evaluator`] with a backend picked at run time from those built in.
//!
//! The graph takes `input` float32 (batch, planes, 8, 8) and returns
//! `logits` (batch, NUM_ACTIONS), `value` (batch,) in [-1, 1] and, from
//! exports that have it, `turns_left` (batch,). The number of input planes
//! gives the net's mode.

use std::path::Path;

use clew_core::encode::{FEATURE_PLANES, NUM_PLANES, NUM_PLANES_SINGLE};
use clew_search::player::Evaluator;

/// A loaded net.
pub trait Net: Evaluator {
    /// Input planes a position.
    fn in_planes(&self) -> usize;
    /// The backend's name, for the log.
    fn backend(&self) -> &'static str;
}

/// (single steps, features) for a net's number of input planes.
pub fn input_mode(in_planes: usize) -> Result<(bool, bool), String> {
    match in_planes {
        p if p == NUM_PLANES => Ok((false, false)),
        p if p == NUM_PLANES_SINGLE => Ok((true, false)),
        p if p == NUM_PLANES + FEATURE_PLANES => Ok((false, true)),
        p if p == NUM_PLANES_SINGLE + FEATURE_PLANES => Ok((true, true)),
        p => Err(format!("a net with {p} input planes isn't one Clew knows")),
    }
}

/// The backends built in, the default first.
pub const BACKENDS: &[&str] = &[
    #[cfg(feature = "ort")]
    "ort",
    #[cfg(feature = "tract")]
    "tract",
];

/// Loads `path` with `backend` (one of [`BACKENDS`]) and `threads` for
/// its own work (0: the backend's default).
pub fn load(path: &Path, backend: &str, threads: usize) -> Result<Box<dyn Net>, String> {
    let _ = threads;
    match backend {
        #[cfg(feature = "tract")]
        "tract" => Ok(Box::new(tract::TractNet::load(path)?)),
        #[cfg(feature = "ort")]
        "ort" => Ok(Box::new(ort::OrtNet::load(path, threads)?)),
        _ => Err(format!("no backend {backend:?} in this build (built in: {})", BACKENDS.join(", "))),
    }
}

#[cfg(feature = "tract")]
mod tract {
    use std::collections::HashMap;
    use std::path::Path;

    use clew_search::player::Evaluator;
    use tract_onnx::prelude::*;

    use tract_onnx::tract_hir::infer::Factoid;

    type Plan = std::sync::Arc<TypedRunnableModel>;

    /// Plans are optimized for one batch size each (a symbolic batch runs
    /// several times slower), made the first time a size comes up.
    pub struct TractNet {
        /// Typed, with the batch symbolic.
        model: TypedModel,
        batch: Symbol,
        plans: HashMap<usize, Plan>,
        in_planes: usize,
    }

    fn err(e: impl std::fmt::Display) -> String {
        format!("tract: {e:#}")
    }

    impl TractNet {
        pub fn load(path: &Path) -> Result<TractNet, String> {
            let model = tract_onnx::onnx().model_for_path(path).map_err(err)?;
            let fact = model.input_fact(0).map_err(err)?.clone();
            let in_planes = fact
                .shape
                .dims()
                .nth(1)
                .and_then(|d| d.concretize())
                .and_then(|d| if let TDim::Val(v) = d { usize::try_from(v).ok() } else { None })
                .ok_or("tract: the net's input has no fixed number of planes")?;
            let batch = model.symbols.sym("batch");
            let model = model
                .with_input_fact(
                    0,
                    f32::fact([batch.to_dim(), in_planes.to_dim(), 8.to_dim(), 8.to_dim()]).into(),
                )
                .map_err(err)?
                .into_typed()
                .map_err(err)?;
            Ok(TractNet { model, batch, plans: HashMap::new(), in_planes })
        }

        fn plan(&mut self, n: usize) -> Result<&Plan, String> {
            if !self.plans.contains_key(&n) {
                let subs = HashMap::from([(self.batch.clone(), n.to_dim())]);
                let plan = self
                    .model
                    .set_symbols(&subs)
                    .map_err(err)?
                    .into_optimized()
                    .map_err(err)?
                    .into_runnable()
                    .map_err(err)?;
                self.plans.insert(n, plan);
            }
            Ok(&self.plans[&n])
        }
    }

    impl Evaluator for TractNet {
        fn evaluate(
            &mut self,
            input: &[f32],
            n: usize,
            planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            let x = Tensor::from_shape(&[n, planes, 8, 8], input).map_err(err)?;
            let out = self.plan(n)?.run(tvec!(x.into())).map_err(err)?;
            logits.clear();
            logits.extend_from_slice(out[0].try_as_plain_ram().map_err(err)?.as_slice::<f32>().map_err(err)?);
            values.clear();
            values.extend_from_slice(out[1].try_as_plain_ram().map_err(err)?.as_slice::<f32>().map_err(err)?);
            turns.clear();
            if let Some(t) = out.get(2) {
                turns.extend_from_slice(t.try_as_plain_ram().map_err(err)?.as_slice::<f32>().map_err(err)?);
            }
            Ok(())
        }
    }

    impl super::Net for TractNet {
        fn in_planes(&self) -> usize {
            self.in_planes
        }
        fn backend(&self) -> &'static str {
            "tract"
        }
    }
}

#[cfg(feature = "ort")]
mod ort {
    use std::path::Path;
    use std::sync::OnceLock;

    use clew_search::player::Evaluator;
    use ort::environment::Environment;
    use ort::session::Session;
    use ort::value::TensorRef;

    pub struct OrtNet {
        session: Session,
        in_planes: usize,
        /// The export has the `turns_left` output.
        turns: bool,
    }

    fn err(e: impl std::fmt::Display) -> String {
        format!("onnxruntime: {e}")
    }

    /// ONNX Runtime's environment. A process can have only one, so a net
    /// loaded in place of another shares it.
    fn environment() -> Result<&'static Environment, String> {
        static ENV: OnceLock<Environment> = OnceLock::new();
        if let Some(env) = ENV.get() {
            return Ok(env);
        }
        let env = ort::init().with_name("clew").with_telemetry(false).build().map_err(err)?;
        Ok(ENV.get_or_init(|| env))
    }

    impl OrtNet {
        pub fn load(path: &Path, threads: usize) -> Result<OrtNet, String> {
            let mut builder = Session::builder(environment()?).map_err(err)?;
            if threads > 0 {
                builder = builder.with_intra_threads(threads).map_err(err)?;
            }
            let session = builder.commit_from_file(path).map_err(err)?;
            let in_planes = session.inputs()[0]
                .dtype()
                .tensor_shape()
                .and_then(|s| s.get(1).copied())
                .filter(|&d| d > 0)
                .ok_or("onnxruntime: the net's input has no fixed number of planes")?
                as usize;
            let turns = session.outputs().iter().any(|o| o.name() == "turns_left");
            Ok(OrtNet { session, in_planes, turns })
        }
    }

    impl Evaluator for OrtNet {
        fn evaluate(
            &mut self,
            input: &[f32],
            n: usize,
            planes: usize,
            logits: &mut Vec<f32>,
            values: &mut Vec<f32>,
            turns: &mut Vec<f32>,
        ) -> Result<(), String> {
            let x = TensorRef::from_array_view(([n, planes, 8, 8], input)).map_err(err)?;
            let out = self.session.run(ort::inputs!["input" => x]).map_err(err)?;
            let (_, l) = out["logits"].try_extract_tensor::<f32>().map_err(err)?;
            let (_, v) = out["value"].try_extract_tensor::<f32>().map_err(err)?;
            logits.clear();
            logits.extend_from_slice(l);
            values.clear();
            values.extend_from_slice(v);
            turns.clear();
            if self.turns {
                let (_, t) = out["turns_left"].try_extract_tensor::<f32>().map_err(err)?;
                turns.extend_from_slice(t);
            }
            Ok(())
        }
    }

    impl super::Net for OrtNet {
        fn in_planes(&self) -> usize {
            self.in_planes
        }
        fn backend(&self) -> &'static str {
            "ort"
        }
    }
}
