//! The `/systemone` endpoint of llama.cpp: a decision model that reads a
//! `state` and answers each of the `questions` with a choice and a probability
//! for each option, no text. Its bodies have no `messages`, no `choices` and no
//! response id, so they are rewritten here into the chat shape the rest of the
//! program reads.

use crate::json::text_of;
use serde_json::{Map, Value, json};
use std::hash::{DefaultHasher, Hash, Hasher};

fn object<'a>(v: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

/// One `name: value` line for each entry.
fn lines(entries: &Map<String, Value>) -> String {
    entries
        .iter()
        .map(|(name, value)| format!("{name}: {}\n", text_of(value, false)))
        .collect()
}

/// A `/systemone` request as a chat request: the questions and their options
/// are the system message, the state is the user message.
pub(crate) fn request(v: &Value) -> Option<Value> {
    let (state, questions) = (object(v, "state")?, object(v, "questions")?);
    let mut asked = String::new();
    for (name, question) in questions {
        let kind = question.get("type").map(|v| text_of(v, false)).unwrap_or_default();
        let instructions = question.get("instructions").map(|v| text_of(v, false)).unwrap_or_default();
        asked.push_str(&format!("{name} ({kind}): {instructions}\n"));
        match object(question, "criteria") {
            Some(options) => {
                for (option, description) in options {
                    asked.push_str(&format!("- {option}: {}\n", text_of(description, false)));
                }
            }
            None => asked.push_str(&lines(question.as_object()?)),
        }
    }
    Some(json!({
        "model": v.get("model"),
        "messages": [
            {"role": "system", "content": asked},
            {"role": "user", "content": lines(state)},
        ],
    }))
}

/// A `/systemone` response as a finished chat response: one line for each
/// answer, then its options, the most probable first.
pub(crate) fn response(v: &Value) -> Option<Value> {
    let answers = object(v, "answers")?;
    let mut text = String::new();
    for (name, answer) in answers {
        let choice = answer.get("choice").map(|v| text_of(v, false)).unwrap_or_default();
        text.push_str(&format!("{name}: {choice}"));
        if let Some(confidence) = answer.get("confidence").and_then(Value::as_f64) {
            text.push_str(&format!(" (confidence {confidence:.2})"));
        }
        text.push('\n');
        let mut options: Vec<(&String, f64)> = object(answer, "probabilities")
            .into_iter()
            .flatten()
            .filter_map(|(option, p)| Some((option, p.as_f64()?)))
            .collect();
        options.sort_by(|a, b| b.1.total_cmp(&a.1));
        let width = options.iter().map(|(option, _)| option.chars().count()).max().unwrap_or(0);
        for (option, p) in options {
            text.push_str(&format!("  {option:<width$}  {:>6.2}%\n", p * 100.0));
        }
    }
    // why: the response has no id. A router shows the same response on two
    // connections, and a chat is kept once per id, so the id is made from the
    // content: the two copies get the same one.
    let mut hasher = DefaultHasher::new();
    v.to_string().hash(&mut hasher);
    Some(json!({
        "id": format!("systemone-{:016x}", hasher.finish()),
        "model": v.get("model"),
        "usage": v.get("usage"),
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
    }))
}
