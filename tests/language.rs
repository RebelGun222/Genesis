use genesis::{language::*, storage};
use std::fs;

fn ask(d: &mut Dialogue, q: &str) -> Answer {
    let Response::Answer(a) = d.respond(q).unwrap() else {
        panic!("expected a grounded answer")
    };
    assert!(a.visits <= MAX_VISITS);
    a
}
fn tell(d: &mut Dialogue, s: &str) {
    assert!(matches!(d.respond(s).unwrap(), Response::Learned { .. }));
}

#[test]
fn distinguishes_direct_derived_unsupported_and_exception() {
    let mut d = Dialogue::default();
    tell(&mut d, "  БАРСИК  —  это  кот. ");
    tell(&mut d, "кот это животное");
    d.respond("/источник Учебник").unwrap();
    tell(&mut d, "животное умеет дышать");
    let a = ask(&mut d, "Умеет ли Барсик дышать?");
    assert_eq!(a.verdict, Verdict::Yes);
    assert_eq!(a.proofs[0].len(), 3);
    assert_eq!(a.proofs[0][2].source, "учебник");
    assert_eq!(ask(&mut d, "Барсик - животное?").proofs[0].len(), 2);
    assert_eq!(ask(&mut d, "Животное — кот?").verdict, Verdict::Unknown);
    assert_eq!(ask(&mut d, "Кот умеет летать?").verdict, Verdict::Unknown);
    assert_eq!(d.episodes(), 3);
    tell(&mut d, "Барсик не умеет дышать");
    assert_eq!(ask(&mut d, "Барсик умеет дышать?").verdict, Verdict::No);
    assert_eq!(ask(&mut d, "Кот умеет дышать?").verdict, Verdict::Yes);
}

#[test]
fn closest_level_is_complete_and_conflicting_links_do_not_transmit() {
    for order in [["а — б", "а — в"], ["а — в", "а — б"]] {
        let mut d = Dialogue::default();
        for entry in order
            .into_iter()
            .chain(["б умеет читать", "в не умеет читать"])
        {
            tell(&mut d, entry);
        }
        let result = ask(&mut d, "а умеет читать?");
        assert_eq!(result.verdict, Verdict::Conflict);
        assert_eq!(result.proofs.len(), 2);
        d.respond("/источник Боб").unwrap();
        tell(&mut d, "а — не в");
        assert_eq!(ask(&mut d, "а — в?").verdict, Verdict::Conflict);
        assert_eq!(ask(&mut d, "а умеет читать?").verdict, Verdict::Yes);
        tell(&mut d, "б — в");
        assert_eq!(ask(&mut d, "а — в?").verdict, Verdict::Conflict);
        tell(&mut d, "в умеет спать");
        assert_eq!(ask(&mut d, "а умеет спать?").verdict, Verdict::Unknown);
    }
}

#[test]
fn repeat_conflict_and_deliberate_correction_survive_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("язык.sqlite");
    let mut d = Dialogue::open(&path).unwrap();
    tell(&mut d, "Кит умеет плавать");
    assert_eq!(d.respond("кит умеет плавать.").unwrap(), Response::Repeated);
    assert!(matches!(
        d.respond("кит не умеет плавать"),
        Err(Error::Opposite)
    ));
    assert_eq!(d.episodes(), 1);
    d.respond("/источник атлас").unwrap();
    tell(&mut d, "Кит не умеет плавать");
    drop(d);
    let mut d = Dialogue::open(&path).unwrap();
    let a = ask(&mut d, "Кит умеет плавать?");
    assert_eq!(a.verdict, Verdict::Conflict);
    d.respond("/источник атлас").unwrap();
    tell(&mut d, "исправь: кит умеет плавать");
    drop(d);
    let mut d = Dialogue::open(&path).unwrap();
    assert_eq!(ask(&mut d, "Кит умеет плавать?").verdict, Verdict::Yes);
    let b = storage::load(&path).unwrap();
    assert_eq!(b.memory().total(), 3);
    let id = b.memory().episodes()[0].belief_id.unwrap();
    let belief = &b.knowledge().beliefs()[id];
    assert_eq!(belief.evidence.len(), 2);
    assert!(belief.evidence.values().all(|&v| v == 1.));
}

#[test]
fn forecast_and_prompt_are_not_evidence_even_after_eviction() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("text.db");
    let mut d = Dialogue::open(&path).unwrap();
    tell(&mut d, "Дым — кот");
    tell(&mut d, "Снег умеет прыгать");
    for i in 0..70 {
        tell(&mut d, &format!("вещь{i} умеет прыгать"));
    }
    let snapshot = fs::read(&path).unwrap();
    let guess = d.respond("Предположи Дым умеет прыгать?").unwrap();
    assert!(matches!(guess,Response::Guess{score:v,..} if v.is_finite()));
    assert_eq!(ask(&mut d, "Дым умеет прыгать?").verdict, Verdict::Unknown);
    assert!(matches!(
        d.respond("Спроси меня").unwrap(),
        Response::Prompt(_)
    ));
    drop(d);
    let mut d = Dialogue::open(&path).unwrap();
    assert!(matches!(d.respond("да"), Err(Error::NoQuestion)));
    assert_eq!(guess, d.respond("Предположи Дым умеет прыгать?").unwrap());
    assert_eq!(fs::read(&path).unwrap(), snapshot);
    d.respond("/спроси").unwrap();
    tell(&mut d, "нет");
    assert_eq!(d.episodes(), 73);
    assert_eq!(ask(&mut d, "Дым умеет прыгать?").verdict, Verdict::No);
    assert_eq!(d.respond("/спроси").unwrap(), Response::NoCandidate);
}

#[test]
fn graph_cycles_limits_and_invalid_inputs() {
    let mut d = Dialogue::default();
    for s in ["а — б", "б — а"] {
        tell(&mut d, s);
    }
    assert_eq!(ask(&mut d, "а — в?").verdict, Verdict::Unknown);
    for s in [
        "",
        "а — а",
        "а — б — в",
        "а умеет летать и петь",
        "а умеет летать? да",
        "я думаю кот умеет летать",
        "предположи а умеет читать",
        "да",
        "исправь: а умеет летать",
    ] {
        assert!(d.respond(s).is_err(), "{s}");
    }
    assert_eq!(d.episodes(), 2);
    for i in 0..=MAX_HOPS {
        tell(&mut d, &format!("узел{i} — узел{}", i + 1));
    }
    assert_eq!(ask(&mut d, "узел0 умеет спать?").verdict, Verdict::Limit);
    for i in 0..MAX_VISITS {
        tell(&mut d, &format!("объект — тип{i}"));
    }
    let a = ask(&mut d, "объект умеет читать?");
    assert_eq!((a.verdict, a.visits), (Verdict::Limit, MAX_VISITS));
    assert!(a.proofs.is_empty());
}

#[test]
fn failed_write_stops_session_and_rolls_back_both_layers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.db");
    let mut d = Dialogue::open(&path).unwrap();
    tell(&mut d, "Луна — спутник");
    let conn = rusqlite::Connection::open(&path).unwrap();
    conn.execute_batch(
        "CREATE TRIGGER stop BEFORE UPDATE ON priorities_v1 BEGIN SELECT RAISE(ABORT,'stop'); END;",
    )
    .unwrap();
    assert!(matches!(
        d.respond("Спутник умеет летать"),
        Err(Error::Storage(_))
    ));
    assert!(matches!(
        d.respond("Луна умеет летать?"),
        Err(Error::Closed)
    ));
    drop(d);
    let mut d = Dialogue::open(&path).unwrap();
    assert_eq!(d.episodes(), 1);
    assert_eq!(ask(&mut d, "Луна умеет летать?").verdict, Verdict::Unknown);
    assert_eq!(storage::load(&path).unwrap().priorities().count(), 1);
}

#[test]
fn peer_counts_exclude_conflicts_and_do_not_repeat_sources_or_groups() {
    let mut d = Dialogue::default();
    for line in [
        "Мир — робот",
        "Мир — ученик",
        "Луч — робот",
        "Луч — ученик",
        "Луч умеет петь",
        "Лис — робот",
        "Лис не умеет петь",
        "Тень — ученик",
        "Тень умеет петь",
        "Звук умеет петь",
    ] {
        tell(&mut d, line);
    }
    d.respond("/источник Олег").unwrap();
    tell(&mut d, "Луч умеет петь");
    tell(&mut d, "Тень не умеет петь");
    let r = d.respond("предположи мир умеет петь?").unwrap();
    assert!(matches!(r, Response::Guess { yes: 1, no: 1, .. }));
    assert_eq!(ask(&mut d, "Мир умеет петь?").verdict, Verdict::Unknown);
}

#[test]
fn cli_preserves_a_russian_conversation_across_processes() {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("тест памяти.sqlite3");
    let run = |text: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_genesis"))
            .arg("--state")
            .arg(&db)
            .arg("chat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
        let reply = child.wait_with_output().unwrap();
        assert!(reply.status.success());
        String::from_utf8(reply.stdout).unwrap()
    };
    run("/источник Кирилл\r\nРэй — пёс.\r\nПёс умеет плавать.\r\n/выход\r\n");
    let before = fs::read(&db).unwrap();
    let reply = run("Рэй умеет плавать?\nКто такой Рэй?\nЯ не знаю.\n");
    assert!(reply.contains("рэй — пёс [кирилл] → пёс умеет плавать [кирилл]"));
    assert!(reply.contains("Не распознал"));
    assert_eq!(before, fs::read(&db).unwrap());
}
