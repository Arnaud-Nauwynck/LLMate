package com.llmate.programs;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.programs.ProgramRunner.*;
import java.util.List;
import org.junit.jupiter.api.Test;

class GraalJsProgramRunnerTest {

    private final ProgramRunner runner = new GraalJsProgramRunner();
    private final Limits limits = Limits.defaults(1_700_000_000_000L);

    @Test
    void aProgramWithoutToolsReturnsItsValueAndLogs() {
        var out = runner.run("console.log('hi', {a: 1}); return [1, 2, 3].map(x => x * 2);", List.of(), limits);
        assertThat(out).isEqualTo(new Finished("[2,4,6]", "hi {\"a\":1}\n"));
        assertThat(runner.run("return 'text';", List.of(), limits)).isEqualTo(new Finished("text", ""));
        assertThat(runner.run("const x = 1;", List.of(), limits)).isEqualTo(new Finished("", ""));
    }

    @Test
    void aToolCallSuspendsTheProgramUntilItIsAnswered() {
        String code = "const w = await tools.weather({city: 'Paris'}); return w.temp + 1;";
        var first = runner.run(code, List.of(), limits);
        assertThat(first).isEqualTo(new Suspended(List.of(new Pending(0, "weather", "{\"city\":\"Paris\"}")), ""));
        var second = runner.run(code, List.of(new Call("weather", "{\"city\":\"Paris\"}", "{\"temp\":20}")), limits);
        assertThat(second).isEqualTo(new Finished("21", ""));
    }

    @Test
    void parallelCallsAreReturnedTogetherAndSequentialOnesOneAtATime() {
        String parallel = "const [a, b] = await Promise.all([tools.f(1), tools.g(2)]); return a + b;";
        assertThat(runner.run(parallel, List.of(), limits)).isEqualTo(new Suspended(
                List.of(new Pending(0, "f", "1"), new Pending(1, "g", "2")), ""));
        assertThat(runner.run(parallel, List.of(new Call("f", "1", "10"), new Call("g", "2", "5")), limits))
                .isEqualTo(new Finished("15", ""));
        String sequential = "const a = await tools.f(1); const b = await tools.g(a); return b;";
        assertThat(runner.run(sequential, List.of(new Call("f", "1", "7")), limits))
                .isEqualTo(new Suspended(List.of(new Pending(1, "g", "7")), ""));
    }

    @Test
    void aReplayThatDoesNotMatchTheAnsweredCallsFails() {
        var out = runner.run("return await tools.f(1);", List.of(new Call("g", "1", "0")), limits);
        assertThat(out).isInstanceOfSatisfying(Failed.class, f -> assertThat(f.kind()).isEqualTo(FailureKind.REPLAY_MISMATCH));
    }

    @Test
    void errorsTimeoutsAndLimitsAreReported() {
        assertThat(runner.run("throw new Error('boom');", List.of(), limits)).isEqualTo(new Failed(FailureKind.ERROR, "Error: boom", ""));
        var loop = runner.run("while (true) {}", List.of(), new Limits(300, Long.MAX_VALUE, 50, 100, 100, 0));
        assertThat(loop).isInstanceOfSatisfying(Failed.class, f -> assertThat(f.kind()).isEqualTo(FailureKind.TIMEOUT));
        var statements = runner.run("let i = 0; while (true) { i++; }", List.of(), new Limits(5_000, 10_000, 50, 100, 100, 0));
        assertThat(statements).isInstanceOfSatisfying(Failed.class, f -> assertThat(f.kind()).isEqualTo(FailureKind.LIMIT));
        var calls = runner.run("for (let i = 0; i < 5; i++) await tools.f(i); return 1;",
                List.of(new Call("f", "0", "0"), new Call("f", "1", "0"), new Call("f", "2", "0")), new Limits(5_000, 1_000_000, 3, 100, 100, 0));
        assertThat(calls).isInstanceOfSatisfying(Failed.class, f -> assertThat(f.kind()).isEqualTo(FailureKind.LIMIT));
    }

    @Test
    void theProgramHasNoAccessToTheHost() {
        for (String attempt : List.of("return typeof Java", "return typeof process", "return typeof require",
                "return typeof java", "return typeof fetch", "return typeof Packages")) {
            var out = runner.run(attempt, List.of(), limits);
            assertThat(out).as(attempt).isEqualTo(new Finished("undefined", ""));
        }
        var out = runner.run("return Java.type('java.lang.System').getProperty('user.home')", List.of(), limits);
        assertThat(out).isInstanceOf(Failed.class);
    }

    @Test
    void timeAndRandomnessAreTheSameOnEveryRun() {
        String code = "return [Date.now(), new Date().getTime(), Math.random()];";
        assertThat(runner.run(code, List.of(), limits)).isEqualTo(runner.run(code, List.of(), limits));
        assertThat(((Finished) runner.run(code, List.of(), limits)).result()).startsWith("[1700000000000,1700000000000,");
    }
}
