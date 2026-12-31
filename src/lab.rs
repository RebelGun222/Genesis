//! Two-step demo. The reward rule belongs exclusively to the environment.
use genesis::{
    life::{self, Decision, Environment, Outcome},
    motivation::Drive,
    world::Budget,
};
struct Fork(u8);
impl Environment for Fork {
    fn start(&self) -> u8 {
        0
    }
    fn available(&self, s: u8) -> u8 {
        match s {
            0 => 3,
            1 | 2 => 1,
            _ => 0,
        }
    }
    fn outcome(&self, s: u8, a: u8) -> Outcome {
        if s == 0 {
            Outcome {
                next: a + 1,
                reward: 0.,
                terminal: false,
            }
        } else {
            Outcome {
                next: 0,
                reward: if s == self.0 + 1 { 1. } else { -1. },
                terminal: false,
            }
        }
    }
}

pub(super) fn explain(d: &Decision) {
    let motive = match d.inquiry.drive {
        Drive::Curiosity => "новизна",
        Drive::Uncertainty => "неопределённость",
        Drive::Contradiction => "противоречие",
        Drive::Unfinished => "незавершённость",
    };
    println!(
        "Выбор {}. Сигнал «{}» предложил действие {}. Локальных предсказателей {}.",
        d.action,
        motive,
        d.inquiry_action,
        d.specialists.len()
    );
    println!(
        "Изменчивость {:.1}%. Глубина {}. Временных ветвей {}.",
        d.regulation.pressure * 100.,
        d.depth,
        d.active_branches
    );
    for b in &d.bids {
        let forecast = b
            .expected_return
            .map_or_else(|| "первая проба".into(), |x| format!("{x:+.3}"));
        println!(
            "  {}   прогноз {}   мотивация +{:.3}   неопределённость +{:.3}   итог {:+.3}",
            b.action, forecast, b.drive_bonus, b.local_bonus, b.score
        );
    }
}

pub(super) async fn simulate(path: &str, steps: u8, side: u8) -> super::Result<()> {
    let run = life::live(path, &Fork(side), steps, Budget::default()).await?;
    for c in run.cycles {
        let t = c.observation;
        println!(
            "\nЭпизод {}. Состояние {}.",
            c.reflection.episode.episode_id, t.state
        );
        explain(&c.decision);
        use genesis::plasticity::Change;
        match c.reflection.change {
            Change::Created => println!("Выделена ветвь для изменившегося правила."),
            Change::Retired => println!("Временная ветвь снята."),
            Change::Unchanged => {}
        }
        println!(
            "Переход в {}. Награда {:+.2}. Ошибка нейросети {:+.3}.",
            t.next, t.reward, c.reflection.episode.error
        );
    }
    let reason = match run.stop {
        life::Stop::Terminal => "конец эпизода",
        life::Stop::NoAction => "нет доступных действий",
        life::Stop::Steps => "лимит шагов",
        life::Stop::Work => "лимит планирования",
    };
    println!("Остановка — {reason}. Оценено исходов {}.", run.evaluations);
    Ok(())
}
