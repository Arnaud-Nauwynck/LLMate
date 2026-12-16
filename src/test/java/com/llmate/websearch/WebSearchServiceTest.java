package com.llmate.websearch;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.llmate.config.LlmateProperties.WebSearchConfig;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class WebSearchServiceTest {

    private static WebSearchConfig cfg(String backend, String url, String key) {
        var c = new WebSearchConfig();
        c.setBackend(backend);
        c.setUrl(url);
        c.setApiKey(key);
        return c;
    }

    @Test
    void searxngFiltersByDomainAndKeepsTheLimit() {
        List<String> urls = new ArrayList<>();
        var s = new WebSearchService(cfg("searxng", "http://sx/", null), (method, url, headers, body) -> {
            urls.add(url);
            return "{\"results\":[{\"url\":\"https://a.other.org/1\",\"title\":\"1\",\"content\":\"x\"},"
                    + "{\"url\":\"https://www.example.com/2\",\"title\":\"2\",\"content\":\"y\"},"
                    + "{\"url\":\"https://notexample.com/3\",\"title\":\"3\",\"content\":\"z\"}]}";
        });
        var hits = s.search("a b", List.of("example.com"), null, null);
        assertThat(urls.get(0)).startsWith("http://sx/search?format=json&q=a+b");
        assertThat(hits).extracting(WebSearchService.Result::url).containsExactly("https://www.example.com/2");
    }

    @Test
    void braveSendsTheTokenAndTheCountry() {
        List<String> seen = new ArrayList<>();
        var s = new WebSearchService(cfg("brave", null, "tok"), (method, url, headers, body) -> {
            seen.add(url + "|" + headers.get("X-Subscription-Token"));
            return "{\"web\":{\"results\":[{\"url\":\"https://x.io\",\"title\":\"X\",\"description\":\"d\"}]}}";
        });
        var hits = s.search("q", null, "FR", "high");
        assertThat(seen.get(0)).contains("count=10").contains("country=FR").endsWith("|tok");
        assertThat(hits.get(0).snippet()).isEqualTo("d");
    }

    @Test
    void aBackendNeedsItsSettings() {
        assertThatThrownBy(() -> new WebSearchService(cfg("searxng", null, null), (m, u, h, b) -> ""))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new WebSearchService(cfg("tavily", null, null), (m, u, h, b) -> ""))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> new WebSearchService(cfg("bing", null, "k"), (m, u, h, b) -> ""))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
