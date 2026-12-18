package com.llmate.programs;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import org.graalvm.polyglot.Context;
import org.graalvm.polyglot.Engine;
import org.graalvm.polyglot.HostAccess;
import org.graalvm.polyglot.PolyglotException;
import org.graalvm.polyglot.ResourceLimits;
import org.graalvm.polyglot.Value;

/**
 * {@link ProgramRunner} on GraalJS. The context has no host access (no classes, files, network, threads, processes, native
 * code): the only host function is {@code __call}, behind {@code tools.<name>(args)}. A statement limit and a wall-clock
 * watchdog stop runaway programs. {@code Date.now()} is fixed and {@code Math.random()} seeded, so a replay of the same
 * code makes the same calls in the same order.
 */
public class GraalJsProgramRunner implements ProgramRunner {

    private static final String PRELUDE = """
            (function (host, clock, seed) {
              const tools = new Proxy({}, { get(_, name) {
                if (typeof name !== 'string' || name === 'then') return undefined;
                return (args) => {
                  const r = host.call(name, JSON.stringify(args === undefined ? null : args));
                  if (r === undefined || r === null) return new Promise(() => {});
                  let v = r;
                  try { v = JSON.parse(r); } catch (e) { }
                  return Promise.resolve(v);
                };
              } });
              for (const n of ['Java', 'Packages', 'java', 'javax', 'com', 'org', 'edu', 'net']) { try { delete globalThis[n]; } catch (e) { } }
              const RealDate = Date;
              globalThis.Date = class extends RealDate {
                constructor(...a) { if (a.length === 0) super(clock); else super(...a); }
                static now() { return clock; }
              };
              let s = seed >>> 0;
              Math.random = () => {
                s = (s + 0x6D2B79F5) >>> 0;
                let t = s;
                t = Math.imul(t ^ (t >>> 15), t | 1);
                t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
                return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
              };
              const logs = [];
              const fmt = (a) => typeof a === 'string' ? a : (() => { try { return JSON.stringify(a); } catch (e) { return String(a); } })();
              const console = { log: (...a) => host.log(a.map(fmt).join(' ')) };
              console.info = console.warn = console.error = console.debug = console.log;
              return (fn) => fn(tools, console).then(
                (v) => host.done(typeof v === 'string' ? v : v === undefined ? '' : (JSON.stringify(v) ?? '')),
                (e) => host.fail(e !== null && typeof e === 'object' && e.message !== undefined
                  ? (e.name || 'Error') + ': ' + e.message : String(e)));
            })
            """;

    private final Engine engine = Engine.newBuilder().option("engine.WarnInterpreterOnly", "false")
            .logHandler(java.io.OutputStream.nullOutputStream()).build();

    /** The host object the program reaches: the replay log, the pending calls and the captured logs of one run. */
    public static final class Host {
        private final List<Call> answered;
        private final Limits limits;
        private final List<Pending> pending = new ArrayList<>();
        private final StringBuilder logs = new StringBuilder();
        private int index;
        private String mismatch;
        private boolean tooMany;
        private String result;
        private String error;

        private final java.util.function.BiFunction<String, String, String> inline;

        Host(List<Call> answered, Limits limits, java.util.function.BiFunction<String, String, String> inline) {
            this.answered = answered;
            this.limits = limits;
            this.inline = inline;
        }

        /** Called by {@code tools.<name>(args)}: the recorded result, or null (and a pending call) when there is none yet. */
        @HostAccess.Export
        public String call(String name, String arguments) {
            if (inline != null) {
                String r = inline.apply(name, arguments);
                if (r != null) {
                    return r;
                }
            }
            int i = index++;
            if (i >= limits.maxToolCalls()) {
                tooMany = true;
                throw new IllegalStateException("the program made more than " + limits.maxToolCalls() + " tool calls");
            }
            if (i < answered.size()) {
                Call c = answered.get(i);
                if (!c.name().equals(name) || !c.arguments().equals(arguments)) {
                    mismatch = "tool call " + i + " is " + name + "(" + arguments + ") but the recorded one is " + c.name() + "("
                            + c.arguments() + ")";
                    throw new IllegalStateException(mismatch);
                }
                return c.result() == null ? "" : c.result();
            }
            pending.add(new Pending(i, name, arguments));
            return null;
        }

        @HostAccess.Export
        public void done(String result) {
            this.result = result;
        }

        @HostAccess.Export
        public void fail(String error) {
            this.error = error;
        }

        @HostAccess.Export
        public void log(String line) {
            if (logs.length() < limits.maxLogChars()) {
                logs.append(line, 0, Math.min(line.length(), limits.maxLogChars() - logs.length())).append('\n');
            }
        }
    }

    @Override
    public Outcome run(String code, List<Call> answered, Limits limits, java.util.function.BiFunction<String, String, String> inline) {
        Host host = new Host(answered, limits, inline);
        ResourceLimits resources = ResourceLimits.newBuilder().statementLimit(limits.maxStatements(), null).build();
        AtomicBoolean timedOut = new AtomicBoolean();
        try (Context context = Context.newBuilder("js").engine(engine).allowHostAccess(HostAccess.EXPLICIT)
                .allowAllAccess(false).allowCreateThread(false).allowNativeAccess(false).allowIO(false)
                .allowHostClassLookup(c -> false).resourceLimits(resources).build()) {
            Thread watchdog = Thread.ofVirtual().unstarted(() -> {
                try {
                    Thread.sleep(limits.maxRunMillis());
                    timedOut.set(true);
                    context.close(true);
                } catch (InterruptedException e) {
                    // finished in time
                }
            });
            watchdog.start();
            try {
                Value apply = context.eval("js", PRELUDE).execute(host, limits.clockMillis(), code.hashCode());
                Value main = context.eval("js", "(async function (tools, console) {\n" + code + "\n})");
                apply.execute(main);
                // the promise jobs run when control returns to the engine; force them
                context.eval("js", "0");
                if (host.error != null) {
                    return new Failed(host.tooMany ? FailureKind.LIMIT : host.mismatch != null ? FailureKind.REPLAY_MISMATCH
                            : FailureKind.ERROR, host.error, host.logs.toString());
                }
                if (host.result != null) {
                    String r = host.result;
                    return new Finished(r.length() > limits.maxResultChars() ? r.substring(0, limits.maxResultChars()) : r,
                            host.logs.toString());
                }
                if (!host.pending.isEmpty()) {
                    return new Suspended(host.pending, host.logs.toString());
                }
                return new Failed(FailureKind.ERROR, "the program never finished (it awaits something that never resolves)",
                        host.logs.toString());
            } finally {
                watchdog.interrupt();
            }
        } catch (PolyglotException e) {
            FailureKind kind = e.isResourceExhausted() ? FailureKind.LIMIT
                    : timedOut.get() || e.isCancelled() ? FailureKind.TIMEOUT : FailureKind.ERROR;
            String msg = kind == FailureKind.TIMEOUT ? "the program ran longer than " + limits.maxRunMillis() + " ms"
                    : kind == FailureKind.LIMIT ? "the program used more than " + limits.maxStatements() + " statements"
                    : e.getMessage();
            return new Failed(kind, msg, host.logs.toString());
        }
    }
}
