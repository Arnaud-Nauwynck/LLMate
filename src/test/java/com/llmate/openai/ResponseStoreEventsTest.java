package com.llmate.openai;

import static org.assertj.core.api.Assertions.assertThat;

import com.llmate.store.InMemorySharedStore;
import java.util.List;
import org.junit.jupiter.api.Test;

class ResponseStoreEventsTest {

    @Test
    void eventsAreReadBackInEmissionOrderAndDeletedWithTheResponse() {
        var store = new ResponseStore(new InMemorySharedStore());
        List<ResponseStore.Event> events = List.of(
                new ResponseStore.Event("response.created", "{\"sequence_number\":0}"),
                new ResponseStore.Event("response.output_text.delta", "{\"sequence_number\":1,\"delta\":\"hi\"}"),
                new ResponseStore.Event("response.completed", "{\"sequence_number\":2}"));
        store.saveEvents("resp_1", events);

        assertThat(store.events("resp_1")).containsExactlyElementsOf(events);
        assertThat(store.events("resp_unknown")).isEmpty();

        store.delete("resp_1");
        assertThat(store.events("resp_1")).isEmpty();
    }
}
