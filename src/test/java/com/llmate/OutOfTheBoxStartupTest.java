package com.llmate;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.gateway.LlmGateway;
import javax.sql.DataSource;
import org.junit.jupiter.api.Test;
import org.springframework.context.ConfigurableApplicationContext;

/**
 * The application as main() runs it starts with no configuration at all: no provider keys, no database
 * (LLMate_work-s5u). With spring.datasource.url set, Boot's DataSource is there again.
 */
class OutOfTheBoxStartupTest {

    private static final String[] QUIET = {"--server.port=0", "--spring.main.banner-mode=off",
            "--logging.level.root=WARN", "--management.endpoints.web.exposure.include=health"};

    private static ConfigurableApplicationContext run(String... extra) {
        String[] args = new String[QUIET.length + extra.length];
        System.arraycopy(QUIET, 0, args, 0, QUIET.length);
        System.arraycopy(extra, 0, args, QUIET.length, extra.length);
        return LLMateApplication.application().run(args);
    }

    @Test
    void startsWithoutKeysOrDatabase() {
        try (var ctx = run()) {
            assertThat(ctx.isActive()).isTrue();
            assertThat(ctx.getBean(LlmGateway.class)).isNotNull();
            assertThat(ctx.getBeanProvider(DataSource.class).getIfAvailable()).isNull();
        }
    }

    @Test
    void aConfiguredDatasourceUrlStillGivesADataSource() {
        try (var ctx = run("--spring.datasource.url=jdbc:h2:mem:llmate-oob;DB_CLOSE_DELAY=-1")) {
            assertThat(ctx.getBean(DataSource.class)).isNotNull();
        }
    }
}
