//! Measures how often the turn Clew plays (the most visited path, one
//! decision at a time) differs from the most visited turn (visits summed
//! over every order reaching the same final position).
//!
//! Plays games against itself, setups sampled, each turn searched in
//! stages; after each stage the tree is compared. One tab-separated line
//! per turn and stage on stdout.
//!
//! cargo run --release -p clew-engine --example turn_choice -- NET GAMES SEED STAGES...

#[path = "../src/net.rs"]
#[allow(dead_code)]
mod net;

use clew_search::player::{Control, Player};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        return Err("usage: turn_choice NET GAMES SEED STAGES...".into());
    }
    let mut net = net::load(std::path::Path::new(&args[1]), "ort", 4)?;
    let games: u32 = args[2].parse().map_err(|_| "GAMES")?;
    let seed: u64 = args[3].parse().map_err(|_| "SEED")?;
    let stages: Vec<u32> =
        args[4..].iter().map(|s| s.parse().map_err(|_| "STAGE")).collect::<Result<_, _>>()?;
    let (single, features) = net::input_mode(net.in_planes())?;
    let batch = 16;
    println!(
        "game\tturn\tstage\troot_n\tturn_n\tturns\tnodes\tcomplete\tsame\tgreedy\tgreedy_n\tgreedy_q\tgreedy_rank\tbest\tbest_n\tbest_q\tsecond_n"
    );
    for g in 0..games {
        let mut p = Player::new(seed.wrapping_mul(1000).wrapping_add(u64::from(g)));
        p.set_single(single);
        p.set_features(features);
        p.new_game();
        // The final analysis then counts the staged playouts and only
        // finishes the turn.
        p.keep_tree = true;
        let mut turn = 0u32;
        while p.in_setup() {
            let r = p.analyse(&mut *net, 256, 256, batch, &mut || Control::Continue, &mut |_| {})?;
            p.make_move(&r.notation)?;
        }
        loop {
            turn += 1;
            let mut done = 0u32;
            let mut over = false;
            for &stage in &stages {
                let (n, _) = p.ponder(&mut *net, stage - done, batch, &mut || false)?;
                if done == 0 && n == 0 && p.root_edges().is_empty() {
                    over = true;
                    break;
                }
                done = stage;
                let Some(c) = p.turn_choice() else { break };
                println!(
                    "{g}\t{turn}\t{stage}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}",
                    c.root_visits,
                    c.turn_visits,
                    c.turns,
                    c.nodes,
                    c.complete as u8,
                    c.same as u8,
                    c.greedy,
                    c.greedy_visits,
                    c.greedy_q.map_or("".into(), |q| format!("{q:.4}")),
                    c.greedy_rank.map_or("".into(), |r| r.to_string()),
                    c.best,
                    c.best_visits,
                    c.best_q,
                    c.second_visits
                );
            }
            if over {
                break;
            }
            // Play what Clew would: its own search's turn (the most visited
            // path, finished where it stopped short).
            let r = p.analyse(
                &mut *net,
                *stages.last().unwrap(),
                256,
                batch,
                &mut || Control::Continue,
                &mut |_| {},
            );
            let notation = match r {
                Ok(r) => r.notation,
                Err(_) => break,
            };
            if p.make_move(&notation).is_err() {
                break;
            }
            if turn > 200 {
                break;
            }
        }
        eprintln!("game {g} done, {turn} turns");
    }
    Ok(())
}
