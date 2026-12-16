package com.llmate.routing;

import com.llmate.config.LlmateProperties;
import com.llmate.exception.LlmException;
import com.llmate.gateway.LlmGateway;
import com.llmate.memory.LlmChatMemoryService;
import com.llmate.provider.ProviderRegistry;
import java.util.List;

/** Public bridge to the package-private {@link RouterTestSupport} for tests in other packages. */
public final class RouterTestSupportAccess {

    private RouterTestSupportAccess() {
    }

    public record Fixture(LlmGateway gateway, ProviderRegistry registry, LlmateProperties props, LlmRouter router,
            RouterTestSupport.FakeAdapter adapter) {
        public int callCount() {
            return adapter.calls.size();
        }

        public com.llmate.model.LlmChatRequest lastRequest() {
            return adapter.calls.get(adapter.calls.size() - 1);
        }
    }

    public static Fixture scripted(String id, String text) {
        return of(new RouterTestSupport.FakeAdapter(id).thenOk(text));
    }

    /** A fake whose streamed answer is {@code stream} (e.g. a sink the test emits into step by step). */
    public static Fixture scriptedStream(String id, java.util.function.Supplier<reactor.core.publisher.Flux<com.llmate.model.LlmStreamChunk>> stream) {
        return of(new RouterTestSupport.FakeAdapter(id).thenStream(stream));
    }

    /** As {@link #scripted} with the response cache enabled. */
    public static Fixture scriptedCached(String id, String text) {
        var a = new RouterTestSupport.FakeAdapter(id).thenOk(text);
        var rig = new RouterTestSupport.Rig().configure(p -> p.getCache().setEnabled(true)).build(a);
        return new Fixture(rig.gateway, rig.registry, rig.props, rig.router, a);
    }

    /** As {@link #scripted}, with extra configuration (e.g. a {@code model-list} entry) applied before the startup. */
    public static Fixture scriptedWith(String id, String text, java.util.function.Consumer<LlmateProperties> configure) {
        var a = new RouterTestSupport.FakeAdapter(id).thenOk(text);
        var rig = new RouterTestSupport.Rig().configure(configure).build(a);
        return new Fixture(rig.gateway, rig.registry, rig.props, rig.router, a);
    }

    /** A scripted fake served through a configured model group {@code group} (its provider type is the fake factory's). */
    public static Fixture scriptedGroup(String id, String text, String group) {
        return scriptedGroup(id, text, group, e -> { });
    }

    /** As {@link #scriptedGroup(String, String, String)}, the model-list entry adjusted by {@code entry} first. */
    public static Fixture scriptedGroup(String id, String text, String group,
            java.util.function.Consumer<LlmateProperties.ModelEntry> entry) {
        var a = new RouterTestSupport.FakeAdapter(id).thenOk(text);
        var props = new LlmateProperties();
        var e = new LlmateProperties.ModelEntry();
        e.setName(group);
        e.setProvider("openai-compatible");
        e.setModel("m");
        e.setApiKey("k");
        e.setBaseUrl("http://x");
        entry.accept(e);
        props.getModelList().add(e);
        var providers = new ProviderRegistry(List.of(a));
        var deployments = new DeploymentRegistry(props, providers, List.of(new DeploymentGroupTest.FakeFactory()), () -> 0.0);
        var router = new LlmRouter(providers, props, deployments);
        var gateway = new LlmGateway(router, providers, List.of(), new LlmChatMemoryService(), props,
                new RetryPolicy(props), RoutingMetrics.none(), d -> { }, () -> 0.0);
        return new Fixture(gateway, providers, props, router, a);
    }

    /** First answer is a tool call {@code name(arguments)}, the second one is {@code text}. */
    public static Fixture scriptedToolThenText(String id, String name, String arguments, String text) {
        var call = new com.llmate.model.LlmToolCall("call_1", name, arguments);
        var a = new RouterTestSupport.FakeAdapter(id).then(() -> new com.llmate.model.LlmChatResponse("id", id, "m",
                List.of(new com.llmate.model.LlmChoice(0, new com.llmate.model.LlmMessage(com.llmate.model.MessageRole.ASSISTANT,
                        "", List.of(call), null, null), "tool_calls")), com.llmate.model.LlmUsage.of(1, 1), java.time.Instant.now()))
                .thenOk(text);
        return of(a);
    }

    /** Streamed: the first round streams the tool call {@code name(arguments)}; the second streams {@code deltas}. */
    public static Fixture streamingToolThenText(String id, String name, String arguments, String... deltas) {
        return streamingToolThenDeltas(id, name, arguments, 0, deltas);
    }

    /** A streamed answer that asks for all the given tool calls in one chunk, then streams the deltas as the text answer. */
    public static Fixture streamingToolCallsThenText(String id, List<com.llmate.model.LlmToolCall> calls, String... deltas) {
        var a = new RouterTestSupport.FakeAdapter(id)
                .thenStream(() -> reactor.core.publisher.Flux.just(
                        new com.llmate.model.LlmStreamChunk("s", id, "m", null, false, null, null, calls, null),
                        com.llmate.model.LlmStreamChunk.done("s", id, "m", com.llmate.model.LlmUsage.empty())))
                .thenStream(() -> RouterTestSupport.tokens(id, deltas));
        return of(a);
    }

    /** A blocking first round asks for the tool call {@code name(arguments)}; the answer then streams the deltas. */
    public static Fixture scriptedToolThenStreamedText(String id, String name, String arguments, String... deltas) {
        var call = new com.llmate.model.LlmToolCall("call_1", name, arguments);
        var a = new RouterTestSupport.FakeAdapter(id).then(() -> new com.llmate.model.LlmChatResponse("id", id, "m",
                List.of(new com.llmate.model.LlmChoice(0, new com.llmate.model.LlmMessage(com.llmate.model.MessageRole.ASSISTANT,
                        "", List.of(call), null, null), "tool_calls")), com.llmate.model.LlmUsage.of(1, 1), java.time.Instant.now()))
                .thenStream(() -> RouterTestSupport.tokens(id, deltas));
        return of(a);
    }

    /** As {@link #streamingToolThenText}, with {@code gapMillis} between the answer deltas. */
    public static Fixture streamingToolThenDeltas(String id, String name, String arguments, long gapMillis, String... deltas) {
        var call = new com.llmate.model.LlmToolCall("call_1", name, arguments);
        var a = new RouterTestSupport.FakeAdapter(id)
                .thenStream(() -> reactor.core.publisher.Flux.just(
                        new com.llmate.model.LlmStreamChunk("s", id, "m", null, false, null, null, List.of(call), null),
                        com.llmate.model.LlmStreamChunk.done("s", id, "m", com.llmate.model.LlmUsage.empty())))
                .thenStream(() -> {
                    var f = RouterTestSupport.tokens(id, deltas);
                    return gapMillis <= 0 ? f : f.delayElements(java.time.Duration.ofMillis(gapMillis));
                });
        return of(a);
    }

    /** Every answer is the same tool call {@code name(arguments)}: the last scripted behaviour repeats. */
    public static Fixture scriptedToolAlways(String id, String name, String arguments) {
        var call = new com.llmate.model.LlmToolCall("call_1", name, arguments);
        var a = new RouterTestSupport.FakeAdapter(id).then(() -> new com.llmate.model.LlmChatResponse("id", id, "m",
                List.of(new com.llmate.model.LlmChoice(0, new com.llmate.model.LlmMessage(com.llmate.model.MessageRole.ASSISTANT,
                        "", List.of(call), null, null), "tool_calls")), com.llmate.model.LlmUsage.of(1, 1), java.time.Instant.now()));
        return of(a);
    }

    /** First answer asks for the given tool calls in one answer, the second one is {@code text}. */
    public static Fixture scriptedToolCallsThenText(String id, List<com.llmate.model.LlmToolCall> calls, String text) {
        var a = new RouterTestSupport.FakeAdapter(id).then(() -> new com.llmate.model.LlmChatResponse("id", id, "m",
                List.of(new com.llmate.model.LlmChoice(0, new com.llmate.model.LlmMessage(com.llmate.model.MessageRole.ASSISTANT,
                        "", calls, null, null), "tool_calls")), com.llmate.model.LlmUsage.of(1, 1), java.time.Instant.now()))
                .thenOk(text);
        return of(a);
    }

    /** A fake model whose every answer asks for the given tool calls, in one answer. */
    public static Fixture scriptedToolCalls(String id, List<com.llmate.model.LlmToolCall> calls) {
        var a = new RouterTestSupport.FakeAdapter(id).then(() -> new com.llmate.model.LlmChatResponse("id", id, "m",
                List.of(new com.llmate.model.LlmChoice(0, new com.llmate.model.LlmMessage(com.llmate.model.MessageRole.ASSISTANT,
                        "", calls, null, null), "tool_calls")), com.llmate.model.LlmUsage.of(1, 1), java.time.Instant.now()));
        return of(a);
    }

    /** As {@link #streaming}, with extra configuration applied before the startup. */
    public static Fixture streamingWith(String id, java.util.function.Consumer<LlmateProperties> configure, String... deltas) {
        var a = new RouterTestSupport.FakeAdapter(id).thenStream(() -> RouterTestSupport.tokens(id, deltas));
        var rig = new RouterTestSupport.Rig().configure(configure).build(a);
        return new Fixture(rig.gateway, rig.registry, rig.props, rig.router, a);
    }

    public static Fixture streaming(String id, String... deltas) {
        return of(new RouterTestSupport.FakeAdapter(id).thenStream(() -> RouterTestSupport.tokens(id, deltas)));
    }

    public static Fixture failing(String id, LlmException e) {
        return of(new RouterTestSupport.FakeAdapter(id).thenFail(e));
    }

    /** One answer carrying the given thinking blocks (e.g. signed Anthropic ones), then a plain text answer. */
    public static Fixture scriptedThinkingThenText(String id, String text,
            List<java.util.Map<String, Object>> thinkingBlocks, String next) {
        var msg = new com.llmate.model.LlmMessage(com.llmate.model.MessageRole.ASSISTANT, text, null, null, null);
        msg.setThinkingBlocks(thinkingBlocks);
        var a = new RouterTestSupport.FakeAdapter(id).then(() -> new com.llmate.model.LlmChatResponse("id", id, "m",
                List.of(new com.llmate.model.LlmChoice(0, msg, "stop")), com.llmate.model.LlmUsage.of(1, 1),
                java.time.Instant.now())).thenOk(next);
        return of(a);
    }

    private static Fixture of(RouterTestSupport.FakeAdapter a) {
        var rig = new RouterTestSupport.Rig().build(a);
        return new Fixture(rig.gateway, rig.registry, rig.props, rig.router, a);
    }
}
