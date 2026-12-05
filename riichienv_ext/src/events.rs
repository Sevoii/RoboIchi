// SPDX-License-Identifier: Apache-2.0
//! mjai events -> event / kyoku / outcome rows.
//!
//! The row layout is the one documented in `bot/preprocess.py` (event types 0-15, tile37 ids, 255 = none):
//!
//! * event row: `type, actor, target, pai, flags (bit0 tsumogiri), consumed[4]` (255-padded)
//! * kyoku row (one per `start_kyoku`): bakaze, kyoku, honba, kyotaku, oya, dora_marker, scores[4], tehais[4][13]
//! * outcome row (one per `hora` / `ryukyoku`): kind (0 hora, 1 ryukyoku), actor, target, deltas[4], ura[5]
//!
//! Conventions (identical to the reference Python encoder, with the RiichiEnv differences normalised):
//! * `pai` is the tile of `tsumo`/`dahai`/`chi`/`pon`/`daiminkan`/`kakan`; for `dora` and `start_kyoku` it is
//!   the dora marker. For `ankan` it is always 255 (RiichiEnv adds a `pai` to `ankan`; shards do not have it).
//! * `ryukyoku.reason`, `hora.tsumo`, and any other extra field are ignored.
//! * Missing `hora.ura_markers` means no ura markers. A missing `start_game` `names`/`kyoku_first`/`aka_flag`
//!   is irrelevant (they are not part of the event rows).
//! * `?` (unknown tile in a per-player mjai log) encodes as 255.
//!
//! **Perspective view** for seat `s` (`Some(s)`): identical, except `tsumo` rows of other seats have
//! `pai = 255` and `start_kyoku` tehais of other seats are all 255. `None` = omniscient (unmasked).

use serde_json::Value;
use std::fmt;

use crate::codec::TILE_NONE;

pub const EV_START_GAME: u8 = 0;
pub const EV_START_KYOKU: u8 = 1;
pub const EV_TSUMO: u8 = 2;
pub const EV_DAHAI: u8 = 3;
pub const EV_CHI: u8 = 4;
pub const EV_PON: u8 = 5;
pub const EV_DAIMINKAN: u8 = 6;
pub const EV_KAKAN: u8 = 7;
pub const EV_ANKAN: u8 = 8;
pub const EV_DORA: u8 = 9;
pub const EV_REACH: u8 = 10;
pub const EV_REACH_ACCEPTED: u8 = 11;
pub const EV_HORA: u8 = 12;
pub const EV_RYUKYOKU: u8 = 13;
pub const EV_END_KYOKU: u8 = 14;
pub const EV_END_GAME: u8 = 15;

pub const OC_HORA: u8 = 0;
pub const OC_RYUKYOKU: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeError(pub String);

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for EncodeError {}

fn err<T>(msg: impl Into<String>) -> Result<T, EncodeError> {
    Err(EncodeError(msg.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EventRow {
    pub ty: u8,
    pub actor: u8,
    pub target: u8,
    pub pai: u8,
    pub flags: u8,
    pub consumed: [u8; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KyokuRow {
    /// Row index (within the encoder's event stream) of the `start_kyoku` event.
    pub event_row: u32,
    pub bakaze: u8,
    pub kyoku: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub oya: u8,
    pub dora_marker: u8,
    pub scores: [i32; 4],
    pub tehais: [[u8; 13]; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutcomeRow {
    pub event_row: u32,
    pub kind: u8,
    pub actor: u8,
    pub target: u8,
    pub deltas: [i32; 4],
    pub ura: [u8; 5],
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EventTable {
    pub events: Vec<EventRow>,
    pub kyoku: Vec<KyokuRow>,
    pub outcome: Vec<OutcomeRow>,
}

/// mjai tile string -> Tile37. `?` -> 255. Accepts `0m/0p/0s` as red fives.
pub fn tile_str_to_37(s: &str) -> Result<u8, EncodeError> {
    let b = s.as_bytes();
    let honor = |c: u8| match c {
        b'E' => Some(27),
        b'S' => Some(28),
        b'W' => Some(29),
        b'N' => Some(30),
        b'P' => Some(31),
        b'F' => Some(32),
        b'C' => Some(33),
        _ => None,
    };
    match b {
        b"?" => Ok(TILE_NONE),
        [c] => honor(*c).ok_or_else(|| EncodeError(format!("bad tile {s:?}"))),
        [n @ b'0'..=b'9', suit @ (b'm' | b'p' | b's')] => {
            let base = match suit {
                b'm' => 0,
                b'p' => 9,
                _ => 18,
            };
            match n {
                b'0' => Ok(34 + base / 9),
                b'1'..=b'9' => Ok(base + (n - b'1')),
                _ => unreachable!(),
            }
        }
        [b'5', suit @ (b'm' | b'p' | b's'), b'r'] => Ok(match suit {
            b'm' => 34,
            b'p' => 35,
            _ => 36,
        }),
        _ => err(format!("bad tile {s:?}")),
    }
}

fn tile_of(v: &Value, what: &str) -> Result<u8, EncodeError> {
    match v.as_str() {
        Some(s) => tile_str_to_37(s),
        None => err(format!("{what}: tile is not a string: {v}")),
    }
}

fn get_u8(e: &Value, key: &str) -> Result<Option<u8>, EncodeError> {
    match e.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_u64() {
            Some(x) if x <= 255 => Ok(Some(x as u8)),
            _ => err(format!("field {key:?} is not a small integer: {v}")),
        },
    }
}

fn req_u8(e: &Value, key: &str) -> Result<u8, EncodeError> {
    get_u8(e, key)?.ok_or_else(|| EncodeError(format!("missing field {key:?}")))
}

fn i32_array<const N: usize>(e: &Value, key: &str) -> Result<[i32; N], EncodeError> {
    let arr = e.get(key).and_then(Value::as_array).ok_or_else(|| EncodeError(format!("missing array {key:?}")))?;
    if arr.len() != N {
        return err(format!("{key:?} has {} entries, expected {N}", arr.len()));
    }
    let mut out = [0i32; N];
    for (o, v) in out.iter_mut().zip(arr) {
        *o = v.as_i64().and_then(|x| i32::try_from(x).ok()).ok_or_else(|| EncodeError(format!("bad {key:?} entry {v}")))?;
    }
    Ok(out)
}

fn event_type(name: &str) -> Result<u8, EncodeError> {
    Ok(match name {
        "start_game" => EV_START_GAME,
        "start_kyoku" => EV_START_KYOKU,
        "tsumo" => EV_TSUMO,
        "dahai" => EV_DAHAI,
        "chi" => EV_CHI,
        "pon" => EV_PON,
        "daiminkan" => EV_DAIMINKAN,
        "kakan" => EV_KAKAN,
        "ankan" => EV_ANKAN,
        "dora" => EV_DORA,
        "reach" => EV_REACH,
        "reach_accepted" => EV_REACH_ACCEPTED,
        "hora" => EV_HORA,
        "ryukyoku" => EV_RYUKYOKU,
        "end_kyoku" => EV_END_KYOKU,
        "end_game" => EV_END_GAME,
        other => return err(format!("unknown event type {other:?}")),
    })
}

fn bakaze_id(s: &str) -> Result<u8, EncodeError> {
    Ok(match s {
        "E" => 0,
        "S" => 1,
        "W" => 2,
        "N" => 3,
        _ => return err(format!("bad bakaze {s:?}")),
    })
}

/// Incremental encoder of one mjai stream (a whole game, or one perspective of it).
#[derive(Debug, Clone, Default)]
pub struct EventEncoder {
    perspective: Option<u8>,
    pub table: EventTable,
}

impl EventEncoder {
    /// `perspective = None`: omniscient. `Some(seat)`: mask hidden information as seen by `seat`.
    pub fn new(perspective: Option<u8>) -> Self {
        Self { perspective, table: EventTable::default() }
    }

    pub fn perspective(&self) -> Option<u8> {
        self.perspective
    }

    /// Number of event rows so far.
    pub fn len(&self) -> usize {
        self.table.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.table.events.is_empty()
    }

    pub fn clear(&mut self) {
        self.table = EventTable::default();
    }

    /// Encode one mjai event and append its rows. On error nothing is appended.
    pub fn push(&mut self, e: &Value) -> Result<(), EncodeError> {
        let name = e.get("type").and_then(Value::as_str).ok_or_else(|| EncodeError(format!("event without type: {e}")))?;
        let ty = event_type(name)?;
        let row_idx = self.table.events.len() as u32;
        let actor = get_u8(e, "actor")?.unwrap_or(TILE_NONE);
        let target = get_u8(e, "target")?.unwrap_or(TILE_NONE);
        let mut pai = TILE_NONE;
        let mut flags = 0u8;
        let mut consumed = [TILE_NONE; 4];
        if let Some(c) = e.get("consumed").and_then(Value::as_array) {
            if c.len() > 4 {
                return err(format!("consumed has {} tiles", c.len()));
            }
            for (slot, v) in consumed.iter_mut().zip(c) {
                *slot = tile_of(v, "consumed")?;
            }
        }
        // `pai` of every event that has one (ankan excluded, see module docs; tsumo handled below).
        if ty != EV_ANKAN && ty != EV_TSUMO {
            if let Some(v) = e.get("pai") {
                pai = tile_of(v, name)?;
            }
        }
        let mut kyoku_row = None;
        let mut outcome_row = None;
        match ty {
            EV_TSUMO => {
                if self.perspective.is_none_or(|s| s == actor) {
                    pai = tile_of(e.get("pai").unwrap_or(&Value::Null), name)?;
                }
            }
            EV_DAHAI => {
                flags = e.get("tsumogiri").and_then(Value::as_bool).ok_or_else(|| EncodeError("dahai without tsumogiri".into()))? as u8;
            }
            EV_DORA => pai = tile_of(e.get("dora_marker").unwrap_or(&Value::Null), "dora")?,
            EV_START_KYOKU => {
                pai = tile_of(e.get("dora_marker").unwrap_or(&Value::Null), "start_kyoku")?;
                let hands = e.get("tehais").and_then(Value::as_array).ok_or_else(|| EncodeError("start_kyoku without tehais".into()))?;
                if hands.len() != 4 {
                    return err("tehais must have 4 hands");
                }
                let mut tehais = [[TILE_NONE; 13]; 4];
                for (seat, (h, out)) in hands.iter().zip(tehais.iter_mut()).enumerate() {
                    let h = h.as_array().ok_or_else(|| EncodeError("tehai is not an array".into()))?;
                    if h.len() != 13 {
                        return err(format!("tehais must be 4x13 (seat {seat} has {})", h.len()));
                    }
                    if self.perspective.is_some_and(|s| s as usize != seat) {
                        continue; // stays 255
                    }
                    for (slot, v) in out.iter_mut().zip(h) {
                        *slot = tile_of(v, "tehais")?;
                    }
                }
                kyoku_row = Some(KyokuRow {
                    event_row: row_idx,
                    bakaze: bakaze_id(e.get("bakaze").and_then(Value::as_str).unwrap_or(""))?,
                    kyoku: req_u8(e, "kyoku")?,
                    honba: req_u8(e, "honba")?,
                    kyotaku: req_u8(e, "kyotaku")?,
                    oya: req_u8(e, "oya")?,
                    dora_marker: pai,
                    scores: i32_array::<4>(e, "scores")?,
                    tehais,
                });
            }
            EV_HORA => {
                let mut ura = [TILE_NONE; 5];
                if let Some(u) = e.get("ura_markers").and_then(Value::as_array) {
                    if u.len() > 5 {
                        return err("more than 5 ura markers");
                    }
                    for (slot, v) in ura.iter_mut().zip(u) {
                        *slot = tile_of(v, "ura_markers")?;
                    }
                }
                outcome_row = Some(OutcomeRow {
                    event_row: row_idx,
                    kind: OC_HORA,
                    actor,
                    target,
                    deltas: i32_array::<4>(e, "deltas")?,
                    ura,
                });
            }
            EV_RYUKYOKU => {
                outcome_row = Some(OutcomeRow {
                    event_row: row_idx,
                    kind: OC_RYUKYOKU,
                    actor: TILE_NONE,
                    target: TILE_NONE,
                    deltas: i32_array::<4>(e, "deltas")?,
                    ura: [TILE_NONE; 5],
                });
            }
            // ankan: pai deliberately ignored; reach / reach_accepted / start_game / end_*: nothing extra.
            _ => {}
        }
        self.table.events.push(EventRow { ty, actor, target, pai, flags, consumed });
        if let Some(k) = kyoku_row {
            self.table.kyoku.push(k);
        }
        if let Some(o) = outcome_row {
            self.table.outcome.push(o);
        }
        Ok(())
    }

    /// Parse a JSON line and encode it.
    pub fn push_str(&mut self, line: &str) -> Result<(), EncodeError> {
        let v: Value = serde_json::from_str(line).map_err(|e| EncodeError(format!("bad json: {e}")))?;
        self.push(&v)
    }
}

/// Encode a whole event list. See [`EventEncoder`].
pub fn encode_events(events: &[Value], perspective: Option<u8>) -> Result<EventTable, EncodeError> {
    let mut enc = EventEncoder::new(perspective);
    for e in events {
        enc.push(e)?;
    }
    Ok(enc.table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn tiles() {
        assert_eq!(tile_str_to_37("1m").unwrap(), 0);
        assert_eq!(tile_str_to_37("9s").unwrap(), 26);
        assert_eq!(tile_str_to_37("E").unwrap(), 27);
        assert_eq!(tile_str_to_37("C").unwrap(), 33);
        assert_eq!(tile_str_to_37("5mr").unwrap(), 34);
        assert_eq!(tile_str_to_37("5pr").unwrap(), 35);
        assert_eq!(tile_str_to_37("5sr").unwrap(), 36);
        assert_eq!(tile_str_to_37("0s").unwrap(), 36);
        assert_eq!(tile_str_to_37("?").unwrap(), 255);
        assert!(tile_str_to_37("0z").is_err());
        assert!(tile_str_to_37("").is_err());
    }

    #[test]
    fn perspective_masks_tsumo_and_hands() {
        fn hand(t: &str) -> Vec<String> { vec![t.to_string(); 13] }
        let evs = vec![
            json!({"type":"start_game"}),
            json!({"type":"start_kyoku","bakaze":"E","dora_marker":"5m","kyoku":1,"honba":0,"kyotaku":0,"oya":0,
                   "scores":[25000,25000,25000,25000],"tehais":[hand("1m"),hand("2m"),hand("3m"),hand("4m")]}),
            json!({"type":"tsumo","actor":0,"pai":"7s"}),
            json!({"type":"tsumo","actor":1,"pai":"8s"}),
            json!({"type":"dahai","actor":1,"pai":"8s","tsumogiri":true}),
        ];
        let om = encode_events(&evs, None).unwrap();
        assert_eq!(om.events[2].pai, 24);
        assert_eq!(om.events[3].pai, 25);
        assert_eq!(om.kyoku[0].tehais[2], [2; 13]);
        let p1 = encode_events(&evs, Some(1)).unwrap();
        assert_eq!(p1.events[2].pai, 255);
        assert_eq!(p1.events[3].pai, 25);
        assert_eq!(p1.events[4].pai, 25);
        assert_eq!(p1.events[4].flags, 1);
        assert_eq!(p1.kyoku[0].tehais[0], [255; 13]);
        assert_eq!(p1.kyoku[0].tehais[1], [1; 13]);
        assert_eq!(p1.kyoku[0].dora_marker, 4);
    }

    #[test]
    fn ankan_pai_ignored_and_hora_defaults() {
        let evs = vec![
            json!({"type":"ankan","actor":1,"pai":"W","consumed":["W","W","W","W"]}),
            json!({"type":"hora","actor":2,"target":2,"tsumo":true,"deltas":[-1,-2,3,0]}),
            json!({"type":"ryukyoku","reason":"exhaustive_draw","deltas":[0,0,0,0]}),
        ];
        let t = encode_events(&evs, None).unwrap();
        assert_eq!(t.events[0].pai, 255);
        assert_eq!(t.events[0].consumed, [29; 4]);
        assert_eq!(t.outcome[0].ura, [255; 5]);
        assert_eq!(t.outcome[1].kind, OC_RYUKYOKU);
        assert_eq!(t.outcome[1].event_row, 2);
    }

    #[test]
    fn error_leaves_no_rows() {
        let mut enc = EventEncoder::new(None);
        assert!(enc.push(&json!({"type":"dahai","actor":0,"pai":"1m"})).is_err());
        assert!(enc.is_empty());
    }
}
