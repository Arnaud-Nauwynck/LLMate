package com.llmate.codeinterpreter;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.config.LlmateProperties;
import com.llmate.exception.LlmRateLimitException;
import com.llmate.store.InMemorySharedStore;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import org.junit.jupiter.api.Test;

/**
 * Two LLMate instances sharing the store and the sandbox backend (LLMate_work-3lh.5.7): a container created on one is
 * reused, run in, capped, timed and expired on the other; containers the store does not know are deleted as orphans.
 */
class CodeInterpreterSharedStoreTest {

    /** A backend both instances reach (as the pods of one namespace): containers with their creation time. */
    static final class SharedSandbox implements CodeSandbox {
        final Map<String, Instant> running = new ConcurrentHashMap<>();
        final AtomicLong clock;
        long execMs;
        int next;
        /** When set, the container is killed by the next exec or shell (as an OOM kill), with this message. */
        volatile String killWith;

        SharedSandbox(AtomicLong clock) {
            this.clock = clock;
        }

        @Override public String name() { return "fake"; }
        @Override public synchronized String create(String memoryLimit) {
            String id = "cntr_" + next++;
            running.put(id, Instant.ofEpochMilli(clock.get()));
            return id;
        }
        @Override public ExecResult exec(String containerId, String code, Duration timeout) {
            clock.addAndGet(execMs);
            if (killWith != null) {
                return ExecResult.ended(killWith);
            }
            return running.containsKey(containerId) ? new ExecResult("ok\n", List.of(), null, false)
                    : new ExecResult("", List.of(), "gone", false);
        }
        @Override public ShellResult shell(String containerId, List<String> commands, Duration timeout, int maxOutput) {
            if (killWith != null) {
                throw new ContainerEndedException(killWith, null);
            }
            return new ShellResult(List.of(new CommandResult("ok\n", "", 0, false)), List.of());
        }
        @Override public void destroy(String containerId) { running.remove(containerId); }
        @Override public List<Listed> list() {
            return running.entrySet().stream().map(e -> new Listed(e.getKey(), e.getValue())).toList();
        }
    }

    private final AtomicLong clock = new AtomicLong(10_000_000);
    private final SharedSandbox sandbox = new SharedSandbox(clock);
    private final InMemorySharedStore store = new InMemorySharedStore();
    private final LlmateProperties props = new LlmateProperties();

    private CodeInterpreterService instance() {
        props.getCodeInterpreter().setEnabled(true);
        props.getCodeInterpreter().setBackend("fake");
        return new CodeInterpreterService(props, List.of(sandbox), store, clock::get, false);
    }

    @Test
    void aContainerCreatedOnOneInstanceIsUsedOnTheOther() {
        var a = instance();
        var b = instance();
        String id = a.create("key:1", "4g");
        assertThat(b.reuse("key:1", id)).isEqualTo(id);
        assertThat(b.memoryOf(id)).isEqualTo("4g");
        assertThat(b.exec("key:1", id, "print(1)").logs()).isEqualTo("ok\n");
        assertThatThrownBy(() -> b.reuse("key:2", id)).isInstanceOf(CodeInterpreterService.ContainerNotFoundException.class);
        assertThat(a.liveContainers()).isEqualTo(1);
        b.destroy(id);
        assertThat(a.alive(id)).isFalse();
        assertThat(sandbox.running).isEmpty();
    }

    /** An OOM-killed container is freed at once (pod, records, cap), not left until the idle expiry. */
    @Test
    void aContainerThatEndsWhileRunningCodeIsDestroyedOnEveryInstance() {
        props.getCodeInterpreter().setMaxContainersPerKey(1);
        var a = instance();
        var b = instance();
        String id = a.create("key:1", "1g");
        sandbox.killWith = "the sandbox container ran out of memory (limit 1Gi) and was stopped";
        var r = b.exec("key:1", id, "b = bytearray(2**31)");
        assertThat(r.ended()).isTrue();
        assertThat(r.error()).contains("ran out of memory");
        assertThat(sandbox.running).isEmpty();
        assertThat(a.alive(id)).isFalse();
        assertThat(a.liveContainers()).isZero();
        assertThatThrownBy(() -> a.reuse("key:1", id)).isInstanceOf(CodeInterpreterService.ContainerNotFoundException.class);

        sandbox.killWith = null;
        String id2 = a.create("key:1", "1g");
        assertThat(id2).isNotEqualTo(id);
        sandbox.killWith = "the sandbox container ran out of memory (limit 1Gi) and was stopped";
        assertThatThrownBy(() -> b.shell("key:1", id2, List.of("python3 -c 'x = bytearray(2**31)'"), 10, 100))
                .isInstanceOf(CodeSandbox.ContainerEndedException.class).hasMessageContaining("ran out of memory");
        assertThat(sandbox.running).isEmpty();
        assertThat(a.liveContainers()).isZero();
    }

    @Test
    void capsAndTheExecutionWindowCountAllInstances() {
        props.getCodeInterpreter().setMaxContainersPerKey(1);
        props.getCodeInterpreter().setSandboxSecondsPerMinute(60);
        var a = instance();
        var b = instance();
        String id = a.create("key:1", null);
        assertThatThrownBy(() -> b.create("key:1", null)).isInstanceOf(LlmRateLimitException.class);
        b.create("key:2", null);

        sandbox.execMs = 40_000;
        a.exec("key:1", id, "x");
        b.exec("key:1", id, "x");
        assertThatThrownBy(() -> a.exec("key:1", id, "x")).isInstanceOf(LlmRateLimitException.class)
                .hasMessageContaining("60 s per minute");
        clock.addAndGet(61_000);
        b.exec("key:1", id, "x");
    }

    @Test
    void anInstanceExpiresTheContainersOfAnother() {
        var a = instance();
        var b = instance();
        String id = a.create("key:1", null);
        clock.addAndGet(props.getCodeInterpreter().getIdleTimeoutSeconds() * 1000L);
        assertThat(b.reap()).isEqualTo(1);
        assertThat(sandbox.running).isEmpty();
        assertThat(a.alive(id)).isFalse();
    }

    @Test
    void containersTheStoreDoesNotKnowAreDeletedOnceOld() {
        var a = instance();
        sandbox.running.put("cntr_left_by_a_crash", Instant.ofEpochMilli(clock.get()));
        String id = a.create("key:1", null);
        assertThat(a.reap()).isZero();                       // too recent: may be a creation under way elsewhere
        clock.addAndGet(CodeInterpreterService.ORPHAN_MS - 1000);
        a.reuse("key:1", id);                                // still in use
        clock.addAndGet(1000);
        assertThat(a.reap()).isEqualTo(1);
        assertThat(sandbox.running).containsOnlyKeys(id);
    }

    /** The index is kept with compare-and-set, so it works on a backend without SCAN (jdbc), under concurrency. */
    @Test
    void worksOnTheJdbcStoreWithConcurrentCreations() throws Exception {
        org.h2.jdbcx.JdbcDataSource ds = new org.h2.jdbcx.JdbcDataSource();
        ds.setURL("jdbc:h2:mem:ci" + System.nanoTime() + ";MODE=PostgreSQL;DB_CLOSE_DELAY=-1;LOCK_TIMEOUT=10000");
        var jdbc = new com.llmate.store.JdbcSharedStore(ds);
        props.getCodeInterpreter().setEnabled(true);
        props.getCodeInterpreter().setBackend("fake");
        props.getCodeInterpreter().setMaxContainersPerKey(0);
        props.getCodeInterpreter().setMaxContainers(5);
        var a = new CodeInterpreterService(props, List.of(sandbox), jdbc, clock::get, false);
        var b = new CodeInterpreterService(props, List.of(sandbox), jdbc, clock::get, false);
        var pool = java.util.concurrent.Executors.newFixedThreadPool(8);
        var results = new java.util.concurrent.CopyOnWriteArrayList<String>();
        var refused = new java.util.concurrent.atomic.AtomicInteger();
        var futures = new java.util.ArrayList<java.util.concurrent.Future<?>>();
        for (int i = 0; i < 12; i++) {
            var svc = i % 2 == 0 ? a : b;
            String owner = "key:" + i;
            futures.add(pool.submit(() -> {
                try {
                    results.add(svc.create(owner, null));
                } catch (LlmRateLimitException e) {
                    refused.incrementAndGet();
                }
            }));
        }
        for (var f : futures) {
            f.get();
        }
        pool.shutdown();
        assertThat(results).hasSize(5).doesNotHaveDuplicates();
        assertThat(refused.get()).isEqualTo(7);
        assertThat(b.liveContainers()).isEqualTo(5);
    }
}
