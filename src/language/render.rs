use super::{Answer, Claim, Relation, Response, Verdict};
use std::fmt::{self, Display, Formatter};

pub const HELP: &str = "Примеры фраз
  Барсик — кот.
  Кот — животное.
  Кот умеет прыгать.
  Кто такой Барсик?
  Барсик — животное?
  Умеет ли Барсик прыгать?
  Барсик не умеет прыгать.
  Исправь: Барсик умеет прыгать.
  Предположи Барсик умеет летать?
  Спроси меня
  Да / Нет
  /источник Анна
  /помощь   /выход";

fn phrase(c: &Claim, yes: bool) -> String {
    let verb = match (c.relation, yes) {
        (Relation::Is, true) => "—",
        (Relation::Is, false) => "— не",
        (Relation::Can, true) => "умеет",
        (Relation::Can, false) => "не умеет",
    };
    format!("{} {verb} {}", c.subject, c.object)
}

impl Answer {
    fn render(&self, f: &mut Formatter<'_>, summary: bool) -> fmt::Result {
        let derived = self.proofs.iter().any(|path| path.len() > 1);
        let label = match self.verdict {
            Verdict::Yes | Verdict::No if summary && derived => "По цепочке связей",
            Verdict::Yes | Verdict::No if summary => "Из сообщений",
            Verdict::Yes if derived => "Да. Вывод по цепочке.",
            Verdict::No if derived => "Нет. Вывод по цепочке.",
            Verdict::Yes => "Да. Прямое сообщение.",
            Verdict::No => "Нет. Прямое сообщение.",
            Verdict::Unknown => "Пока не знаю.",
            Verdict::Limit => "Достигнут предел поиска. Ответ не установлен.",
            Verdict::Conflict => "Есть противоречие. Нужна проверка.",
        };
        write!(f, "{label}")?;
        for trace in &self.proofs {
            let parts: Vec<_> = trace
                .iter()
                .map(|s| format!("{} [{}]", phrase(&s.claim, s.positive), s.source))
                .collect();
            write!(f, "\n  {}", parts.join(" → "))?;
        }
        Ok(())
    }
}
impl Display for Answer {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.render(f, false)
    }
}
impl Display for Response {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Learned {
                episode, answer, ..
            } => {
                write!(f, "Записано. Эпизод {episode}.")?;
                if answer.verdict == Verdict::Conflict {
                    write!(f, " {answer}")?;
                }
                Ok(())
            }
            Self::Repeated => write!(f, "Этот источник уже сообщал то же самое."),
            Self::Summary { answers, truncated } => {
                if answers.is_empty() {
                    write!(f, "В просмотренных связях ответа нет.")?;
                }
                for (i, a) in answers.iter().enumerate() {
                    if i > 0 {
                        writeln!(f)?;
                    }
                    a.render(f, true)?;
                }
                if *truncated {
                    write!(f, "\nПроверены первые 16 связей. Можно уточнить вопрос.")?;
                }
                Ok(())
            }
            Self::Answer(a) => write!(f, "{a}"),
            Self::Guess{score:v,yes,no} => write!(
                f,
                "Гипотеза без подтверждения. Оценка {v:+.3} от −1 до +1. {}\nДругие объекты общих групп — умеют {yes}, не умеют {no}. Учитываю только прямые сообщения без споров.",
                if v.abs() < 0.1 {
                    "Пока не определился."
                } else if *v > 0. {
                    "Скорее да."
                } else {
                    "Скорее нет."
                }
            ),
            Self::Prompt(c) => write!(f, "{}? Ответьте «да» или «нет».", phrase(c, true)),
            Self::NoCandidate => write!(
                f,
                "Среди просмотренных связей нет открытого вопроса. Добавьте объекты и навыки."
            ),
            Self::Source(s) => write!(f, "Источник следующих сообщений — {s}."),
            Self::Help => write!(f, "{HELP}"),
        }
    }
}
