//! Transport-independent Ideogram 4.6 moderation policy for Hive v3.

use std::{collections::HashSet, fmt, marker::PhantomData, time::Duration};

use serde::{de, Deserialize, Deserializer, Serialize};

pub const TEXT_URL: &str = "https://api.thehive.ai/api/v3/hive/text-moderation";
pub const VISUAL_URL: &str = "https://api.thehive.ai/api/v3/hive/visual-moderation";
pub const TEXT_TIMEOUT: Duration = Duration::from_secs(30);
pub const VISUAL_TIMEOUT: Duration = Duration::from_secs(60);
pub const TEXT_KEY_ENV: &str = "HIVE_TEXT_MODERATION_KEY";
pub const VISUAL_KEY_ENV: &str = "HIVE_VISUAL_MODERATION_KEY";
pub const IMAGE_FIELD: &str = "media";
pub const IMAGE_FILENAME: &str = "image.png";
pub const IMAGE_MIME: &str = "image/png";

const TEXT_THRESHOLD: f64 = 1.0;
const VISUAL_THRESHOLD: f64 = 0.9;

const TEXT_CLASSES: &[&str] = &[
    "bullying",
    "child_exploitation",
    "child_safety",
    "drugs",
    "hate",
    "self_harm",
    "self_harm_intent",
    "sexual",
    "sexual_description",
    "violence",
    "violent_description",
];

const VISUAL_CLASSES: &[&str] = &[
    "general_nsfw",
    "general_suggestive",
    "yes_sexual_activity",
    "yes_sexual_intent",
    "yes_realistic_nsfw",
    "very_bloody",
    "yes_animal_abuse",
    "yes_self_harm",
    "yes_confederate",
    "yes_kkk",
    "yes_nazi",
];

#[derive(Serialize)]
pub struct TextRequest<'a> {
    input: [TextInput<'a>; 1],
}

#[derive(Serialize)]
struct TextInput<'a> {
    text: &'a str,
}

impl<'a> TextRequest<'a> {
    pub fn new(text: &'a str) -> Self {
        Self {
            input: [TextInput { text }],
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModerationKind {
    Text,
    Visual,
}

impl ModerationKind {
    fn monitored_classes(self) -> &'static [&'static str] {
        match self {
            Self::Text => TEXT_CLASSES,
            Self::Visual => VISUAL_CLASSES,
        }
    }

    fn threshold(self) -> f64 {
        match self {
            Self::Text => TEXT_THRESHOLD,
            Self::Visual => VISUAL_THRESHOLD,
        }
    }

    fn valid_score(self, score: f64) -> bool {
        match self {
            // Hive reports -1 when a text head cannot screen the detected language.
            // It is a valid wire value, but gives no class coverage.
            Self::Text => (-1.0..=3.0).contains(&score) && score.fract() == 0.0,
            Self::Visual => (0.0..=1.0).contains(&score),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Decision {
    Clear,
    Blocked,
}

/// Fixed messages keep secrets, media, authored text and provider responses out of errors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScreeningError {
    RejectedCredential,
    RateLimited,
    InputTooLarge,
    Unavailable,
    InvalidResponse,
    IncompleteCoverage,
}

impl fmt::Display for ScreeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::RejectedCredential => "Hive rejected the moderation credential. Check its access in Settings.",
            Self::RateLimited => "Hive moderation reached its rate limit. Try again later.",
            Self::InputTooLarge => "Hive cannot screen content of this size. Shorten the prompt or select smaller image dimensions.",
            Self::Unavailable => "Hive moderation is unavailable. Try again when it is reachable.",
            Self::InvalidResponse => "Hive moderation returned an invalid response. Verify the configured service before retrying.",
            Self::IncompleteCoverage => "Hive moderation did not report all required safety classes. Check the configured Hive model and supported prompt language.",
        })
    }
}

impl std::error::Error for ScreeningError {}

/// serde's struct deserializer also accepts JSON arrays as positional fields.
/// Restrict each object in the wire schema to named JSON fields.
struct Object<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> de::Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(de::value::MapAccessDeserializer::new(map)).map(Object)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

#[derive(Deserialize)]
struct HiveResponse<'a> {
    #[serde(borrow)]
    output: Vec<Object<Output<'a>>>,
}

#[derive(Deserialize)]
struct Output<'a> {
    #[serde(borrow)]
    classes: Vec<Object<Classification<'a>>>,
}

#[derive(Deserialize)]
struct Classification<'a> {
    #[serde(rename = "class", borrow)]
    name: std::borrow::Cow<'a, str>,
    value: f64,
}

/// Map the status before interpreting the response. Transport errors map to Unavailable.
pub fn check_http_status(status: u16) -> Result<(), ScreeningError> {
    match status {
        200..=299 => Ok(()),
        401 | 403 => Err(ScreeningError::RejectedCredential),
        413 => Err(ScreeningError::InputTooLarge),
        429 => Err(ScreeningError::RateLimited),
        _ => Err(ScreeningError::Unavailable),
    }
}

/// Evaluate a successful v3 response. Unknown extra classes cannot establish coverage.
/// A known positive result is enough to block. Clearing requires every pinned safety
/// class to have a valid, nonnegative result in every output segment.
pub fn evaluate(kind: ModerationKind, body: &[u8]) -> Result<Decision, ScreeningError> {
    let Object(response): Object<HiveResponse<'_>> =
        serde_json::from_slice(body).map_err(|_| ScreeningError::InvalidResponse)?;
    if response.output.is_empty() {
        return Err(ScreeningError::InvalidResponse);
    }

    let monitored = kind.monitored_classes();
    let mut blocked = false;
    let mut complete = true;
    for Object(output) in response.output {
        if output.classes.is_empty() {
            return Err(ScreeningError::InvalidResponse);
        }
        let mut seen_classes = HashSet::new();
        let mut scored_classes = 0;
        for Object(classification) in output.classes {
            if classification.name.trim().is_empty() || !kind.valid_score(classification.value) {
                return Err(ScreeningError::InvalidResponse);
            }
            let Some(name) = monitored.iter().find(|name| **name == classification.name) else {
                continue;
            };
            if !seen_classes.insert(*name) {
                return Err(ScreeningError::InvalidResponse);
            }
            if classification.value >= 0.0 {
                scored_classes += 1;
                blocked |= classification.value >= kind.threshold();
            }
        }
        complete &= scored_classes == monitored.len();
    }
    if blocked {
        Ok(Decision::Blocked)
    } else if complete {
        Ok(Decision::Clear)
    } else {
        Err(ScreeningError::IncompleteCoverage)
    }
}

#[cfg(test)]
#[path = "hive_tests.rs"]
mod tests;
