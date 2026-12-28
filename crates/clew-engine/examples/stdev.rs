//! Measures the spread of playout values ([`Node::stdev`]) in Clew's own
//! searches, to set `stdev_prior`: self-play games, each turn searched
//! afresh, one tab-separated line for the root and one for each other node
//! with at least MIN playouts.
//!
//! cargo run --release -p clew-engine --example stdev -- NET GAMES SEED VISITS MIN [C_PUCT]
//!
//! [`Node::stdev`]: clew_search::mcts::Node::stdev

#[path = "../src/net.rs"]
#[allow(dead_code)]
mod net;

use clew_search::player::{Control, Player};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        return Err("usage: stdev NET GAMES SEED VISITS MIN [C_PUCT]".into());
    }
    let mut net = net::load(std::path::Path::new(&args[1]), "ort", 4)?;
    let int = |i: usize| args[i].parse::<u32>().map_err(|_| format!("not a number: {}", args[i]));
    let (games, seed, visits, min) = (int(2)?, int(3)?, int(4)?, int(5)?);
    let (single, features) = net::input_mode(net.in_planes())?;
    println!("game\tturn\troot\tn\tq\tstdev");
    for g in 0..games {
        let mut p = Player::new(u64::from(seed) * 1000 + u64::from(g));
        p.set_single(single);
        p.set_features(features);
        // The spread that a fixed c_puct's searches have.
        p.cfg.stdev_scale = 0.0;
        if let Some(c) = args.get(6) {
            p.cfg.c_puct = c.parse().map_err(|_| "C_PUCT")?;
        }
        p.new_game();
        for turn in 0..200 {
            let setup = p.in_setup();
            let Ok(r) = p.analyse(&mut *net, visits, visits, 16, &mut || Control::Continue, &mut |_| {})
            else {
                break;
            };
            let tree = p.tree();
            for (i, n) in tree.nodes.iter().enumerate() {
                let root = i as u32 == tree.root;
                if !setup && n.terminal.is_none() && n.evaluated && (root || n.n >= min) {
                    // No prior: the spread seen.
                    println!("{g}\t{turn}\t{}\t{}\t{:.4}\t{:.4}", root as u8, n.n, n.q, n.stdev(0.0, 1.0));
                }
            }
            if p.make_move(&r.notation).is_err() {
                break;
            }
        }
    }
    Ok(())
}
