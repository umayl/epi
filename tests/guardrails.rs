use std::{fs, path::Path};

const LIB: &str = include_str!("../src/lib.rs");

#[test]
fn pd0_is_pinned_and_parallel_dependencies_are_opt_in() {
    let manifest = include_str!("../Cargo.toml");
    let lines: Vec<_> = manifest
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    let dependencies = lines.iter().position(|&s| s == "[dependencies]").unwrap();
    let entries: Vec<_> = lines[dependencies + 1..]
        .iter()
        .copied()
        .take_while(|s| !s.starts_with('['))
        .collect();
    assert_eq!(
        entries,
        [
            "pd0 = { git = 'https://github.com/umayl/pd0', rev = 'b5727b8c854498c0951d87c91521bb28a5e8c305' }",
            "rayon = { version = \"=1.10.0\", optional = true }",
            "rayon-core = { version = \"=1.12.1\", optional = true }"
        ]
    );
    assert!(lines.contains(&"parallel = [\"dep:rayon\", \"dep:rayon-core\"]"));
    for section in lines
        .iter()
        .filter(|s| s.starts_with('[') && s.contains("dependencies"))
    {
        assert_eq!(*section, "[dependencies]");
    }
    assert!(!lines
        .iter()
        .any(|s| s.starts_with("[patch") || s.starts_with("build ")));
    assert!(!Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("build.rs")
        .exists());
    let lock = include_str!("../Cargo.lock");
    let packages: Vec<_> = lock.split("[[package]]").collect();
    let pd0 = packages
        .iter()
        .find(|package| package.contains("name = \"pd0\""))
        .expect("pd0 lock entry");
    assert!(pd0.contains(
        "source = \"git+https://github.com/umayl/pd0?rev=b5727b8c854498c0951d87c91521bb28a5e8c305#b5727b8c854498c0951d87c91521bb28a5e8c305\""
    ));
    let epi = packages
        .iter()
        .find(|package| package.contains("name = \"epi\""))
        .expect("epi lock entry");
    assert!(epi.contains("\"pd0\""));
    assert!(epi.contains("\"rayon\""));
}

fn stripped(src: &str) -> String {
    let mut i = 0;
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    while i < bytes.len() {
        let rest = &bytes[i..];
        if rest.starts_with(b"//") {
            i += rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            i += 2;
            let mut depth = 1;
            while depth > 0 {
                if bytes[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if bytes[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else if let Some(hashes) = rest.strip_prefix(b"r").and_then(|raw| {
            let n = raw.iter().take_while(|&&b| b == b'#').count();
            (raw.get(n) == Some(&b'"')).then_some(n)
        }) {
            let closing = format!("\"{}", "#".repeat(hashes));
            i += hashes + 2;
            i += bytes[i..]
                .windows(closing.len())
                .position(|w| w == closing.as_bytes())
                .expect("closed raw literal")
                + closing.len();
        } else if rest[0] == b'"' || (rest[0] == b'\'' && is_char(rest)) {
            let quote = rest[0];
            i += 1;
            while bytes[i] != quote {
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        out.push(b' ');
    }
    String::from_utf8(out).unwrap()
}

fn is_char(rest: &[u8]) -> bool {
    if rest.get(1) == Some(&b'\\') {
        return true;
    }
    std::str::from_utf8(&rest[1..])
        .unwrap()
        .chars()
        .next()
        .is_some_and(|c| rest.get(1 + c.len_utf8()) == Some(&b'\''))
}

fn digit(bytes: &[u8], i: usize) -> bool {
    bytes.get(i).is_some_and(u8::is_ascii_digit)
}

fn digits(bytes: &[u8], i: &mut usize) {
    while digit(bytes, *i) || bytes.get(*i) == Some(&b'_') {
        *i += 1;
    }
}

fn numeric_literals(src: &str) -> Vec<(&str, f64)> {
    let bytes = src.as_bytes();
    let mut numbers = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let preceded =
            i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || b"_.".contains(&bytes[i - 1]));
        if !digit(bytes, i) || preceded {
            i += 1;
            continue;
        }
        let start = i;
        digits(bytes, &mut i);
        let value = match (bytes.get(i), &src[start..i]) {
            (Some(b'x' | b'o' | b'b'), "0") => {
                let base = match bytes[i] {
                    b'x' => 16,
                    b'o' => 8,
                    _ => 2,
                };
                i += 1;
                let first = i;
                while bytes
                    .get(i)
                    .is_some_and(|&b| b == b'_' || (b as char).is_digit(base))
                {
                    i += 1;
                }
                u64::from_str_radix(&src[first..i].replace('_', ""), base).unwrap() as f64
            }
            _ => {
                if bytes.get(i) == Some(&b'.') && digit(bytes, i + 1) {
                    i += 1;
                    digits(bytes, &mut i);
                }
                if matches!(bytes.get(i), Some(b'e' | b'E')) {
                    i += 1;
                    if matches!(bytes.get(i), Some(b'+' | b'-')) {
                        i += 1;
                    }
                    digits(bytes, &mut i);
                }
                src[start..i].replace('_', "").parse().unwrap()
            }
        };
        while bytes
            .get(i)
            .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
        {
            i += 1;
        }
        numbers.push((&src[start..i], value));
    }
    numbers
}

#[test]
fn core_is_parameter_free_and_domain_agnostic() {
    let src = stripped(LIB);
    for (literal, value) in numeric_literals(&src) {
        assert!(
            [0.0, 1.0, 2.0, 16.0].contains(&value),
            "banned literal: {literal}"
        );
    }
    for forbidden in ["step_event", "std::env"] {
        assert!(!src.contains(forbidden), "banned substring: {forbidden}");
    }
    let stems = [
        "sensor", "sabot", "oracle", "router", "chess", "pawn", "knight", "bishop", "rook",
        "queen", "castl", "opponent", "reward", "latent",
    ];
    let exact = [
        "room",
        "rooms",
        "light",
        "lights",
        "board",
        "boards",
        "square",
        "squares",
        "piece",
        "pieces",
        "king",
        "kings",
        "game",
        "games",
        "player",
        "players",
        "material",
        "truth",
        "label",
        "labels",
        "internals",
        "siphon",
        "erode",
        "inject",
        "admit",
        "curiosity",
        "allocate",
        "stimulus",
        "hashmap",
        "hashset",
        "systemtime",
        "instant",
        "thread",
        "unsafe",
        "rand",
        "println",
        "eprintln",
        "print",
        "eprint",
        "dbg",
    ];
    for token in src.split(|c: char| !c.is_ascii_alphanumeric()) {
        let token = token.to_ascii_lowercase();
        assert!(
            !exact.contains(&token.as_str()) && !stems.iter().any(|stem| token.starts_with(stem)),
            "banned token: {token}"
        );
    }
}

#[test]
fn scanner_handles_comments_literals_ranges_and_tuple_indices() {
    let input = r##"/* 9 /* 8 */ */ '5' r#"4"# "3" pd0 f64 'a 0..n x.7 2_0e-1_f64 0x2u32 3"##;
    let stripped = stripped(input);
    assert_eq!(
        numeric_literals(&stripped),
        [("0", 0.0), ("2_0e-1_f64", 2.0), ("0x2u32", 2.0), ("3", 3.0)]
    );
}

#[test]
fn examples_do_not_bypass_epi() {
    fn scan(path: &Path) {
        for entry in fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                scan(&path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let src = fs::read_to_string(&path).unwrap();
                for forbidden in ["internals", "step_event"] {
                    assert!(
                        !src.contains(forbidden),
                        "{} contains {forbidden}",
                        path.display()
                    );
                }
                let src = stripped(&src);
                for escape in ["pd0::", "Forecaster", "Probe", "PD0Lattice", ".lattice("] {
                    assert!(
                        !src.contains(escape),
                        "{} contains {escape}",
                        path.display()
                    );
                }
            }
        }
    }
    scan(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples"));
}
