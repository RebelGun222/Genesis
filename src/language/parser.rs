use super::{Claim, Error, Relation};

#[derive(Debug)]
pub(super) enum Input {
    Tell(Claim, bool, bool),
    Ask(Claim),
    Guess(Claim),
    Source(String),
    Next,
    Describe(String),
    Reply(bool),
    Help,
}

pub(super) fn term(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && s.split(' ').all(|w| {
            !w.is_empty()
                && w.chars().all(|c| c.is_alphanumeric() || c == '-')
                && w.chars().any(|c| c.is_alphanumeric())
                && !matches!(
                    w,
                    "не" | "это"
                        | "умеет"
                        | "ли"
                        | "или"
                        | "и"
                        | "может"
                        | "возможно"
                        | "наверное"
                        | "кажется"
                        | "если"
                        | "что"
                        | "кто"
                        | "почему"
                        | "предположи"
                        | "исправь"
                        | "наверно"
                        | "вроде"
                        | "будто"
                        | "вероятно"
                        | "разве"
                        | "правда"
                        | "думаю"
                        | "нет"
                        | "да"
                )
        })
}

fn claim(text: &str, question: bool) -> Result<(Claim, bool), Error> {
    let s = text
        .replace(" — ", " это ")
        .replace(" – ", " это ")
        .replace(" - ", " это ");
    let s = s.replace(" это это ", " это ");
    let (a, r, b, positive) = if let Some(rest) = s.strip_prefix("умеет ли ").filter(|_| question)
    {
        let (a, b) = rest.split_once(' ').ok_or(Error::Syntax)?;
        (a, Relation::Can, b, true)
    } else if let Some((a, b)) = s.split_once(" не умеет ") {
        (a, Relation::Can, b, false)
    } else if let Some((a, b)) = s.split_once(" умеет ") {
        (a, Relation::Can, b, true)
    } else if let Some((a, b)) = s.split_once(" это ") {
        match b.strip_prefix("не ") {
            Some(b) => (a, Relation::Is, b, false),
            None => (a, Relation::Is, b, true),
        }
    } else {
        return Err(Error::Syntax);
    };
    if !term(a) || !term(b) || (question && !positive) || (r == Relation::Is && a == b) {
        return Err(Error::Syntax);
    }
    Ok((
        Claim {
            subject: a.into(),
            relation: r,
            object: b.into(),
        },
        positive,
    ))
}

pub(super) fn parse(line: &str) -> Result<Input, Error> {
    if line.len() > 512 || line.chars().any(|c| c.is_control() && c != '\t') {
        return Err(Error::Syntax);
    }
    let line = line
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    let line = line.strip_suffix('.').unwrap_or(&line);
    match line {
        "да" => return Ok(Input::Reply(true)),
        "нет" => return Ok(Input::Reply(false)),
        "спроси меня" | "/спроси" => return Ok(Input::Next),
        "/помощь" | "/help" => return Ok(Input::Help),
        _ => {}
    }
    if let Some(source) = line.strip_prefix("/источник ") {
        if term(source) {
            return Ok(Input::Source(source.to_owned()));
        }
        return Err(Error::Syntax);
    }
    if let Some(q) = line.strip_suffix('?') {
        for pattern in ["кто такой ", "кто такая ", "что такое ", "что умеет "]
        {
            if let Some(term_name) = q.strip_prefix(pattern) {
                if term(term_name) {
                    return Ok(Input::Describe(term_name.into()));
                }
                return Err(Error::Syntax);
            }
        }
        if let Some(rest) = q.strip_prefix("предположи ") {
            let (claim, _) = claim(rest, true)?;
            if claim.relation != Relation::Can {
                return Err(Error::Syntax);
            }
            return Ok(Input::Guess(claim));
        }
        let q = q.strip_prefix("правда ли, что ").unwrap_or(q);
        return Ok(Input::Ask(claim(q, true)?.0));
    }
    let fix = line
        .strip_prefix("исправь ")
        .or_else(|| line.strip_prefix("исправь: "));
    let (claim, positive) = claim(fix.unwrap_or(line), false)?;
    Ok(Input::Tell(claim, positive, fix.is_some()))
}
