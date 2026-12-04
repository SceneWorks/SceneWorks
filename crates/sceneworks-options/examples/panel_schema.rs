fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        [] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::schema()).unwrap()
        ),
        ["--domain", "image"] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::image_schema())
                .unwrap()
        ),
        ["--domain", "video"] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::video_schema())
                .unwrap()
        ),
        ["--domain", "audio"] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::audio_schema())
                .unwrap()
        ),
        ["--domain", "training"] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::training_schema())
                .unwrap()
        ),
        ["--domain", "document"] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::document_schema())
                .unwrap()
        ),
        ["--domain", "character"] => println!(
            "{}",
            serde_json::to_string_pretty(&sceneworks_options::panel_schema::character_schema())
                .unwrap()
        ),
        other => panic!("unsupported panel_schema arguments: {other:?}"),
    }
}
