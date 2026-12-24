from types import SimpleNamespace

import pytest

from scripts.caller_simulator import DynamicCaller


class Responses:
    def __init__(self, output_text):
        self.output_text = output_text
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            output_text=self.output_text,
            usage=SimpleNamespace(input_tokens=81, output_tokens=17),
        )


class FakeClient:
    def __init__(self, output_text):
        self.responses = Responses(output_text)

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_caller_responds_to_actual_agent_turn_with_valid_audio_segments():
    caller = DynamicCaller(api_key="test", model="test-model", edge_case="thinking_pause")
    client = FakeClient(
        '{"action":"speak","segments":["Nandimi kosangana.","Nazali na mbula ntuku misato."],'
        '"pause_ms":1400,"interrupt":false}'
    )
    caller.client = client

    result = await caller.respond("Ondimi kosangana? Ozali na mbula boni?")

    assert result.turn.segments == [
        "Nandimi kosangana.",
        "Nazali na mbula ntuku misato.",
    ]
    assert result.turn.pause_ms == 1400
    assert (result.input_tokens, result.output_tokens) == (81, 17)
    assert "Ondimi kosangana? Ozali na mbula boni?" in client.responses.calls[0]["input"]
    assert "thinking pause" in client.responses.calls[0]["instructions"]
    assert "Say numbers as spoken words, not digits." in client.responses.calls[0]["instructions"]
    response_format = client.responses.calls[0]["text"]["format"]
    assert response_format["type"] == "json_schema"
    assert response_format["strict"] is True
    assert response_format["schema"]["additionalProperties"] is False


@pytest.mark.asyncio
async def test_caller_reports_empty_or_incomplete_model_output():
    caller = DynamicCaller(api_key="test", model="test-model")
    caller.client = FakeClient("")

    with pytest.raises(ValueError, match="Caller simulator returned no text"):
        await caller.respond("Ondimi?")


@pytest.mark.asyncio
async def test_caller_rejects_invalid_turn_shape():
    caller = DynamicCaller(api_key="test", model="test-model")
    caller.client = FakeClient(
        '{"action":"speak","segments":["Ee."],"pause_ms":1400,"interrupt":false}'
    )

    with pytest.raises(ValueError, match="Caller pause requires two spoken segments"):
        await caller.respond("Ondimi?")


@pytest.mark.asyncio
async def test_caller_hangup_cannot_smuggle_spoken_text():
    caller = DynamicCaller(api_key="test", model="test-model")
    caller.client = FakeClient(
        '{"action":"hang_up","segments":["I am ending the test."],"pause_ms":0,"interrupt":false}'
    )

    with pytest.raises(ValueError, match="Caller hang-up must not include spoken audio"):
        await caller.respond("Matɔndi, tikala malamu.")


@pytest.mark.asyncio
async def test_interruption_profile_schedules_one_dynamic_barge_in_after_gates():
    caller = DynamicCaller(api_key="test", model="test-model", edge_case="interruption")
    caller.client = FakeClient(
        '{"action":"speak","segments":["Limbisa, nazali na likambo ya kobakisa."],'
        '"pause_ms":0,"interrupt":false}'
    )
    caller.turn_count = 3

    result = await caller.respond(
        "Oyebi ete mwana na yo azwaki fièvre nsima ya mangwele, mpe olingaki koyeba makambo "
        "oyo ekoki kosalisa yo na ntango wana?"
    )

    assert result.turn.interrupt is True
    assert caller.interruption_emitted is False
    assert caller.client.responses.calls[0]["input"].endswith(
        "Interviewer: Oyebi ete mwana na yo azwaki fièvre nsima ya mangwele, mpe olingaki "
        "koyeba makambo oyo ekoki kosalisa yo na ntango wana?"
    )
    caller.mark_interruption_delivered()
    assert caller.interruption_emitted is True


@pytest.mark.asyncio
async def test_interruption_profile_skips_short_agent_turns():
    caller = DynamicCaller(api_key="test", model="test-model", edge_case="interruption")
    caller.client = FakeClient(
        '{"action":"speak","segments":["Limbisa, nazali na likambo ya kobakisa."],'
        '"pause_ms":0,"interrupt":false}'
    )
    caller.turn_count = 3

    result = await caller.respond("Makanisi na yo ezali nini mpo na mangwele?")

    assert result.turn.interrupt is False
    assert caller.interruption_emitted is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "persona,detail", [("worker", "shifts"), ("parent", "fever"), ("grandparent", "radio")]
)
async def test_persona_and_gate(persona, detail):
    caller = DynamicCaller(api_key="test", model="test", persona=persona)
    await caller.close()
    caller.client = FakeClient(
        '{"action":"speak","segments":["Ee."],"pause_ms":0,"interrupt":true}'
    )
    result = await caller.respond("Ondimi?")
    assert not result.turn.interrupt
    assert detail in caller.client.responses.calls[0]["instructions"]


def test_incompatible_profile():
    with pytest.raises(ValueError):
        DynamicCaller(api_key="test", model="test", persona="worker", edge_case="medical_advice")
