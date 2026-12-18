package com.llmate.programs;

import com.llmate.config.LlmateProperties;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.Base64;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

/**
 * The {@code programmatic_tool_calling} emulation's runner, limits and fingerprints ({@code llmate.programmatic-tool-calling.*}).
 * Exists only with {@code enabled=true}. A fingerprint is {@code HMAC-SHA256(secret, call_id + code)}: a client that sends a
 * program back cannot change its code.
 */
@Service
@ConditionalOnProperty(name = "llmate.programmatic-tool-calling.enabled", havingValue = "true")
public class ProgramService {

    private final LlmateProperties.ProgrammaticToolCallingConfig config;
    private final ProgramRunner runner = new GraalJsProgramRunner();
    private final byte[] secret;

    public ProgramService(LlmateProperties props) {
        this.config = props.getProgrammaticToolCalling();
        if (config.getSecret() != null && !config.getSecret().isBlank()) {
            this.secret = config.getSecret().getBytes(StandardCharsets.UTF_8);
        } else {
            this.secret = new byte[32];
            new SecureRandom().nextBytes(secret);
        }
    }

    public LlmateProperties.ProgrammaticToolCallingConfig config() {
        return config;
    }

    public String fingerprint(String callId, String code) {
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(secret, "HmacSHA256"));
            byte[] h = mac.doFinal((callId + "\n" + code).getBytes(StandardCharsets.UTF_8));
            return "pfp_" + Base64.getUrlEncoder().withoutPadding().encodeToString(h);
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    public boolean verify(String callId, String code, String fingerprint) {
        return fingerprint != null && MessageDigest.isEqual(fingerprint(callId, code).getBytes(StandardCharsets.UTF_8),
                fingerprint.getBytes(StandardCharsets.UTF_8));
    }

    /** Runs {@code code}, answering the first calls from {@code answered}. */
    public ProgramRunner.Outcome run(String code, java.util.List<ProgramRunner.Call> answered, long clockMillis,
            java.util.function.BiFunction<String, String, String> inline) {
        ProgramRunner.Limits d = ProgramRunner.Limits.defaults(clockMillis);
        return runner.run(code, answered, new ProgramRunner.Limits(config.getMaxRunMillis(), config.getMaxStatements(),
                config.getMaxToolCalls(), d.maxLogChars(), d.maxResultChars(), clockMillis), inline);
    }

}
