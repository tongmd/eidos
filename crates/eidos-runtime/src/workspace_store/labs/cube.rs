// A sticker is located by its cubie's coordinates and an outward unit normal.
// Permutations map each source sticker to its destination (URFDLB face order).
use super::*;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
type V = [i8; 3];
type Cube = [usize; 54];
const NORMAL: [V; 6] = [
    [0, 1, 0],
    [1, 0, 0],
    [0, 0, 1],
    [0, -1, 0],
    [-1, 0, 0],
    [0, 0, -1],
];
const RIGHT: [V; 6] = [
    [1, 0, 0],
    [0, 0, -1],
    [1, 0, 0],
    [1, 0, 0],
    [0, 0, 1],
    [-1, 0, 0],
];
const DOWN: [V; 6] = [
    [0, 0, 1],
    [0, -1, 0],
    [0, -1, 0],
    [0, 0, -1],
    [0, -1, 0],
    [0, -1, 0],
];
const FACES: &str = "URFDLB";
const RU: &str = "RUru";
const CORE: &str = "RUrDRurd";
// R' L takes the chosen three U corners into the core's working positions.
const TARGET: &str = "rLRUrDRurdlR";
fn geometry(k: usize) -> (V, V) {
    let f = k / 9;
    (
        std::array::from_fn(|i| {
            NORMAL[f][i] + (k as i8 % 3 - 1) * RIGHT[f][i] + ((k as i8 % 9) / 3 - 1) * DOWN[f][i]
        }),
        NORMAL[f],
    )
}
fn generator(face: usize) -> Cube {
    let axis = NORMAL[face].iter().position(|x| *x != 0).unwrap();
    let d = NORMAL[face][axis];
    let rotate = |mut p: V| {
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        (p[a], p[b]) = (d * p[b], -d * p[a]);
        p
    };
    std::array::from_fn(|i| {
        let (p, n) = geometry(i);
        if p[axis] != d {
            return i;
        }
        (0..54)
            .find(|j| geometry(*j) == (rotate(p), rotate(n)))
            .unwrap()
    })
}
static GENERATORS: std::sync::LazyLock<[Cube; 6]> =
    std::sync::LazyLock::new(|| std::array::from_fn(generator));
fn inverse(c: Cube) -> Cube {
    let mut out = [0; 54];
    for (i, j) in c.into_iter().enumerate() {
        out[j] = i;
    }
    out
}
fn apply(c: Cube, g: Cube) -> Cube {
    std::array::from_fn(|i| g[c[i]])
}
fn compose(moves: &[Cube]) -> Cube {
    moves
        .iter()
        .copied()
        .fold(std::array::from_fn(|i| i), apply)
}
fn disturbed(c: Cube) -> BTreeSet<V> {
    (0..54)
        .filter(|i| c[*i] != *i)
        .map(|i| geometry(i).0)
        .collect()
}
fn frame(c: Cube) -> Value {
    let stickers = inverse(c);
    let colors: [[u8; 9]; 6] =
        std::array::from_fn(|f| std::array::from_fn(|i| (stickers[9 * f + i] / 9) as u8));
    let moved = disturbed(c);
    json!({"faces":colors,"solved_cubies":20-moved.len(),"f2l_solved":12-moved.iter().filter(|p|p[1]!=1).count(),"disturbed":moved})
}
struct Puzzle {
    generators: [Cube; 6],
    labels: [String; 6],
    order: [usize; 6],
    indices: Vec<usize>,
}
impl Puzzle {
    fn new(info: &WorkspaceInfo) -> Self {
        let mut rng = StdRng::from_seed(*blake3::hash(info.id.as_bytes()).as_bytes());
        let mut order = std::array::from_fn(|i| i);
        let mut indices = (0..54).filter(|k| k % 9 != 4).collect::<Vec<_>>();
        let blind = info.request.blind_mode;
        if blind {
            order.shuffle(&mut rng);
            indices.shuffle(&mut rng);
        }
        let labels = std::array::from_fn(|i| {
            if blind {
                format!("g{}", order.iter().position(|x| *x == i).unwrap() + 1)
            } else {
                FACES[i..i + 1].to_owned()
            }
        });
        Self {
            generators: *GENERATORS,
            labels,
            order,
            indices,
        }
    }
    fn word(&self, s: &str) -> (Vec<Cube>, Vec<String>) {
        s.chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| {
                let f = FACES.find(c.to_ascii_uppercase()).unwrap();
                let g = self.generators[f];
                if c.is_lowercase() {
                    (inverse(g), format!("{}'", self.labels[f]))
                } else {
                    (g, self.labels[f].clone())
                }
            })
            .unzip()
    }
    fn opaque(&self, c: Cube) -> Vec<usize> {
        let mut inv = [0; 54];
        for (i, k) in self.indices.iter().enumerate() {
            inv[*k] = i
        }
        self.indices.iter().map(|i| inv[c[*i]]).collect()
    }
    fn state(&self, c: Cube, blind: bool) -> Value {
        let mut v = frame(c);
        v["blind_mode"] = json!(blind);
        v["face_order"] = json!(["U", "R", "F", "D", "L", "B"]);
        v["generators"] = json!(self.order.map(|f| self.labels[f].clone()));
        v["permutations"] = json!(self.order.map(|f| self.opaque(self.generators[f])));
        v["state"] = json!(self.opaque(c));
        v
    }
    // An upper-face setup selects any of the four triples. Inverting the
    // conjugated word reverses the cycle. Test requested order on actual cubies.
    fn target(&self, args: &Value) -> Result<String> {
        if ["a", "b", "c"].iter().all(|k| args.get(k).is_none()) {
            return Ok(TARGET.into());
        }
        let corner = |key: &str| -> Result<V> {
            let v = &args[key];
            let corners = [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]];
            if let Some(i) = v.as_u64() {
                return corners
                    .get(i as usize)
                    .copied()
                    .context("invalid corner index");
            }
            if let Some(name) = v.as_str() {
                let label = name.to_ascii_uppercase();
                ensure!(
                    label.len() == 3
                        && label.contains('U')
                        && label.contains(['L', 'R'])
                        && label.contains(['F', 'B']),
                    "expected an upper corner, e.g. UFR"
                );
                return Ok([
                    if label.contains('L') { -1 } else { 1 },
                    1,
                    if label.contains('F') { 1 } else { -1 },
                ]);
            }
            let xyz = serde_json::from_value::<V>(v.clone())?;
            ensure!(corners.contains(&xyz), "expected upper corner");
            Ok(xyz)
        };
        let desired = [corner("a")?, corner("b")?, corner("c")?];
        ensure!(
            desired.iter().collect::<BTreeSet<_>>().len() == 3,
            "distinct corners required"
        );
        let reverse = TARGET
            .chars()
            .rev()
            .map(|c| {
                if c.is_ascii_lowercase() {
                    c.to_ascii_uppercase()
                } else {
                    c.to_ascii_lowercase()
                }
            })
            .collect::<String>();
        for (prefix, suffix) in [("", ""), ("U", "u"), ("u", "U"), ("UU", "uu")] {
            for core in [TARGET, &reverse] {
                let word = format!("{prefix}{core}{suffix}");
                let permutation = compose(&self.word(&word).0);
                if (0..3).all(|i| {
                    let k = (0..9).find(|k| geometry(*k).0 == desired[i]).unwrap();
                    geometry(permutation[k]).0 == desired[(i + 1) % 3]
                }) {
                    return Ok(word);
                }
            }
        }
        anyhow::bail!("unsupported cycle")
    }
    fn trajectory(&self, s: &str) -> Vec<Value> {
        let (moves, names) = self.word(s);
        let mut c = inverse(compose(&moves));
        let mut frames = vec![frame(c)];
        for (g, name) in moves.into_iter().zip(names) {
            c = apply(c, g);
            let mut v = frame(c);
            v["move"] = json!(name);
            frames.push(v)
        }
        frames
    }
}
pub(super) fn initial(info: &WorkspaceInfo, solved: bool) -> Value {
    let p = Puzzle::new(info);
    let c = if solved {
        std::array::from_fn(|i| i)
    } else {
        inverse(compose(&p.word(TARGET).0))
    };
    p.state(c, info.request.blind_mode)
}
pub(super) fn run(w: &Workspace, trial: &str, args: &Value) -> Result<Outcome> {
    let began = std::time::Instant::now();
    let puzzle = Puzzle::new(&w.info);
    let target = if trial == "invoke_strategy" {
        puzzle.target(args)?
    } else {
        TARGET.to_owned()
    };
    let full = compose(&puzzle.word(&target).0);
    let start = inverse(full);
    let mut result = Outcome::new(trial);
    let mut state = Value::Null;
    let ru = compose(&puzzle.word(RU).0);
    let names = puzzle.word(RU).1;
    let supplied = args.get("moves").or_else(|| args.get("sequence"));
    let same = if let Some(s) = supplied {
        let tokens = if let Some(raw) = s.as_str() {
            raw.split_whitespace().map(str::to_owned).collect()
        } else {
            serde_json::from_value::<Vec<String>>(s.clone())?
        };
        ensure!(tokens.len() <= 128, "move limit");
        let mut moves = vec![];
        for t in tokens {
            let f = puzzle
                .labels
                .iter()
                .position(|n| n == t.trim_end_matches('\''))
                .context("unknown move")?;
            let g = puzzle.generators[f];
            moves.push(if t.ends_with('\'') { inverse(g) } else { g });
        }
        compose(&moves) == ru
    } else {
        false
    };
    let witness = w
        .project
        .claims
        .iter()
        .find(|c| c.id == "c_ru_f2l")
        .and_then(|c| c.counterexample.as_ref());
    if trial == "preflight_counterexample" || same || trial == "commutator_ru" {
        ensure!(
            supplied.is_none() || same,
            "different candidate requires a new test"
        );
        let after = apply(start, ru);
        let disturbed: Vec<_> = disturbed(after).into_iter().filter(|p| p[1] != 1).collect();
        ensure!(!disturbed.is_empty(), "missing counterexample");
        let ce = json!({"disturbed":disturbed,"permutation_hash":digest(&ru.as_slice())?});
        result.card =
            json!({"moves":names,"before":frame(start),"after":frame(after),"counterexample":ce});
        if let Some(old) = witness {
            ensure!(*old == ce, "counterexample no longer applies");
            result.free = true;
            result.card["blocked"] = json!(true);
            result.card["replay_us"] = json!(began.elapsed().as_micros());
        } else {
            ensure!(
                trial == "commutator_ru" || same,
                "no counterexample recorded"
            );
            result.refute("c_ru_f2l", ce);
        }
    } else if trial == "commutator_rurd" {
        let changed = disturbed(full);
        let moved = (0..54).filter(|i| full[*i] != *i).count();
        // All 54 sticker images establish the group element independently of input labels.
        let positions: Vec<_> = changed
            .iter()
            .map(|v| {
                let i = (0..54).find(|i| geometry(*i).0 == *v).unwrap();
                geometry(full[i]).0
            })
            .collect();
        ensure!(
            changed.iter().zip(&positions).all(|(a, b)| a != b),
            "corner orientation changed without a cycle"
        );
        ensure!(
            changed.len() == 3
                && changed
                    .iter()
                    .all(|v| v[1] == 1 && v.iter().all(|n| *n != 0))
                && moved == 9
                && compose(&[full; 3]) == compose(&[]),
            "invalid cycle"
        );
        let core = puzzle.word(CORE).1;
        result.card = json!({"moves":core,"target_moves":puzzle.word(TARGET).1,"changed":changed,"preserved_cubies":20-changed.len(),"fixed_stickers":54-moved,"order":3});
        result.establish("c_rurd_cycle","All 54 sticker images checked. The setup conjugate cycles three upper corners and fixes 17 cubies.");
        result.promote(
            "cycle_three_corners",
            "(a, b, c)",
            "Cycle the selected upper corners using a setup conjugate",
            "Target corner triple and orientation",
            "17 other cubies",
            &core.join(" "),
            core.len(),
        );
    } else if trial == "invoke_strategy" {
        let frames = puzzle.trajectory(&target);
        let core = puzzle.trajectory(CORE);
        state = puzzle.state(apply(start, full), w.info.request.blind_mode);
        let counts = |frames: &Vec<Value>| {
            frames
                .iter()
                .map(|v| v["solved_cubies"].clone())
                .collect::<Vec<_>>()
        };
        result.card = json!({"trajectory":counts(&frames),"frames":frames,"core_trajectory":counts(&core),"core_frames":core,"moves":puzzle.word(&target).1});
        for k in [
            "frames",
            "trajectory",
            "core_frames",
            "core_trajectory",
            "moves",
        ] {
            state[k] = result.card[k].clone();
        }
        result.invoke = Some("cycle_three_corners".into());
    } else {
        anyhow::bail!("unknown cube trial")
    }
    if !result.free {
        if state.is_null() {
            state = puzzle.state(start, w.info.request.blind_mode);
        }
        result.state = Some(state);
    }
    Ok(result)
}
pub(super) fn implementation(info: &WorkspaceInfo) -> String {
    Puzzle::new(info).word(CORE).1.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_ordered_upper_triple_has_a_valid_operator() {
        let info = WorkspaceInfo {
            id: "cube".into(),
            request: CreateWorkspaceReq::default(),
            seq: 1,
            spent: 0,
            reserved: 0,
        };
        let p = Puzzle::new(&info);
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    let word = p.target(&json!({"a":a,"b":b,"c":c}));
                    if a == b || a == c || b == c {
                        assert!(word.is_err());
                        continue;
                    }
                    let permutation = compose(&p.word(&word.unwrap()).0);
                    assert_eq!(disturbed(permutation).len(), 3);
                    assert_eq!(compose(&[permutation; 3]), compose(&[]));
                }
            }
        }
    }
}
