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
        other => panic!("unsupported panel_schema arguments: {other:?}"),
    }
}
