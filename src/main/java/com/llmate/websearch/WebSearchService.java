package com.llmate.websearch;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.llmate.config.LlmateProperties;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

/**
 * Pluggable search backend of the emulated {@code web_search} tool (SearxNG, Brave Search or Tavily), run by the gateway
 * for models that have no native search. Enabled by {@code llmate.websearch.backend}.
 */
@Service
@ConditionalOnProperty(name = "llmate.websearch.backend")
public class WebSearchService {

    /** One hit of a search. */
    public record Result(String url, String title, String snippet) {
    }

    /** HTTP call of a backend ({@code body} null for GET); the answer body. Replaceable in tests. */
    public interface Transport {
        String send(String method, String url, Map<String, String> headers, String body) throws Exception;
    }

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final String backend;
    private final String url;
    private final String apiKey;
    private final int maxResults;
    private final Transport transport;

    public WebSearchService(LlmateProperties props) {
        this(props.getWebsearch(), httpTransport(Duration.ofSeconds(props.getWebsearch().getTimeoutSeconds())));
    }

    public WebSearchService(LlmateProperties.WebSearchConfig cfg, Transport transport) {
        this.backend = cfg.getBackend() == null ? "" : cfg.getBackend().toLowerCase(Locale.ROOT);
        this.url = cfg.getUrl();
        this.apiKey = cfg.getApiKey();
        this.maxResults = Math.max(1, cfg.getMaxResults());
        this.transport = transport;
        if (!List.of("searxng", "brave", "tavily").contains(backend)) {
            throw new IllegalArgumentException("llmate.websearch.backend must be searxng, brave or tavily: " + cfg.getBackend());
        }
        if ("searxng".equals(backend) && (url == null || url.isBlank())) {
            throw new IllegalArgumentException("llmate.websearch.url is required for the searxng backend");
        }
        if (!"searxng".equals(backend) && (apiKey == null || apiKey.isBlank())) {
            throw new IllegalArgumentException("llmate.websearch.api-key is required for the " + backend + " backend");
        }
    }

    /** Number of results for a {@code search_context_size} ({@code low}, {@code medium}, {@code high}). */
    int limit(String contextSize) {
        if ("low".equals(contextSize)) {
            return Math.min(3, maxResults);
        }
        return "high".equals(contextSize) ? Math.max(10, maxResults) : maxResults;
    }

    /**
     * Runs one query. {@code allowedDomains} keeps the hits of those domains (and their subdomains) only; {@code country} is an
     * ISO code of the user's location, used by backends that localise.
     */
    public List<Result> search(String query, List<String> allowedDomains, String country, String contextSize) {
        int n = limit(contextSize);
        boolean filtered = allowedDomains != null && !allowedDomains.isEmpty();
        // the filter runs after the backend (except tavily's include_domains): ask for more hits to keep n of them
        int ask = filtered && !"tavily".equals(backend) ? Math.min(n * 4, 50) : n;
        try {
            List<Result> hits = switch (backend) {
                case "searxng" -> searxng(query, ask);
                case "brave" -> brave(query, ask, country);
                default -> tavily(query, ask, allowedDomains);
            };
            List<Result> out = new ArrayList<>();
            for (Result r : hits) {
                if (r.url() != null && !r.url().isBlank() && (!filtered || inDomains(r.url(), allowedDomains))) {
                    out.add(r);
                    if (out.size() == n) {
                        break;
                    }
                }
            }
            return out;
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IllegalStateException("web search (" + backend + ") failed: " + e.getMessage(), e);
        }
    }

    static boolean inDomains(String url, List<String> domains) {
        String host;
        try {
            host = URI.create(url).getHost();
        } catch (IllegalArgumentException e) {
            return false;
        }
        if (host == null) {
            return false;
        }
        String h = host.toLowerCase(Locale.ROOT);
        for (String d : domains) {
            String dom = d.toLowerCase(Locale.ROOT).replaceFirst("^https?://", "").replaceFirst("/.*$", "");
            if (h.equals(dom) || h.endsWith("." + dom)) {
                return true;
            }
        }
        return false;
    }

    private List<Result> searxng(String query, int n) throws Exception {
        String base = url.endsWith("/") ? url.substring(0, url.length() - 1) : url;
        JsonNode root = MAPPER.readTree(transport.send("GET", base + "/search?format=json&q=" + enc(query),
                Map.of("Accept", "application/json"), null));
        return results(root.path("results"), "url", "title", "content");
    }

    private List<Result> brave(String query, int n, String country) throws Exception {
        String base = url == null || url.isBlank() ? "https://api.search.brave.com/res/v1/web/search" : url;
        String u = base + "?count=" + Math.min(n, 20) + "&q=" + enc(query)
                + (country != null && country.length() == 2 ? "&country=" + enc(country) : "");
        JsonNode root = MAPPER.readTree(transport.send("GET", u,
                Map.of("Accept", "application/json", "X-Subscription-Token", apiKey), null));
        return results(root.path("web").path("results"), "url", "title", "description");
    }

    private List<Result> tavily(String query, int n, List<String> domains) throws Exception {
        String base = url == null || url.isBlank() ? "https://api.tavily.com/search" : url;
        Map<String, Object> req = new LinkedHashMap<>();
        req.put("query", query);
        req.put("max_results", n);
        if (domains != null && !domains.isEmpty()) {
            req.put("include_domains", domains);
        }
        JsonNode root = MAPPER.readTree(transport.send("POST", base,
                Map.of("Content-Type", "application/json", "Authorization", "Bearer " + apiKey), MAPPER.writeValueAsString(req)));
        return results(root.path("results"), "url", "title", "content");
    }

    private static List<Result> results(JsonNode arr, String urlField, String titleField, String snippetField) {
        List<Result> out = new ArrayList<>();
        for (JsonNode r : arr) {
            out.add(new Result(r.path(urlField).asText(""), r.path(titleField).asText(""), r.path(snippetField).asText("")));
        }
        return out;
    }

    private static String enc(String s) {
        return URLEncoder.encode(s, StandardCharsets.UTF_8);
    }

    private static Transport httpTransport(Duration timeout) {
        HttpClient client = HttpClient.newBuilder().connectTimeout(timeout).build();
        return (method, url, headers, body) -> {
            HttpRequest.Builder b = HttpRequest.newBuilder(URI.create(url)).timeout(timeout);
            headers.forEach(b::header);
            b.method(method, body == null ? HttpRequest.BodyPublishers.noBody() : HttpRequest.BodyPublishers.ofString(body));
            HttpResponse<String> r = client.send(b.build(), HttpResponse.BodyHandlers.ofString());
            if (r.statusCode() / 100 != 2) {
                throw new IllegalStateException("HTTP " + r.statusCode());
            }
            return r.body();
        };
    }
}
