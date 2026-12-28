use scirust_mcp::registry::{McpTool, ToolRegistry};
use serde_json::json;
#[test]
fn trader_guard_runs_before_dispatch_without_affecting_other_tools() {
    let mut registry = ToolRegistry::new();
    for name in ["trader_market_data", "echo"]
    {
        registry.register(McpTool {
            name: name.into(),
            description: String::new(),
            input_schema: json!({"type":"object"}),
            handler: Box::new(Ok),
        });
    }
    let invalid = json!({"ohlcv":[[1,2]]});
    assert!(
        registry
            .call("trader_market_data", invalid.clone())
            .is_err()
    );
    assert_eq!(registry.call("echo", invalid.clone()).unwrap(), invalid);
}
