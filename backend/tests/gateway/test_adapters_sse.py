import pytest

from app.gateway.providers._sse import SSEParser, SSEvent


def parse(data: bytes, size: int) -> list[SSEvent]:
    parser = SSEParser()
    return [e for i in range(0, len(data), size) for e in parser.feed(data[i : i + size])]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("size", [1, 2, 3, 5, 1000])
def test_any_newline_style_and_any_chunk_boundary(newline, size):
    text = "\ufeff: comment\nevent: note\ndata: Zoë 🚲\ndata:  two\nid: 7\n\ndata:x\n\n: ping\n\n"
    # Feed one more line so that a lone trailing CR is resolved either way.
    data = (text + "data: last\n\n").replace("\n", newline).encode()
    assert parse(data, size) == [
        SSEvent("Zoë 🚲\n two", "note"),
        SSEvent("x"),
        SSEvent("last"),
    ]


def test_an_event_cut_off_by_the_end_of_the_stream_is_not_delivered():
    assert parse(b'data: {"a": 1}\n\ndata: {"b": 2}\n', 4) == [SSEvent('{"a": 1}')]


def test_event_name_without_data_is_dropped_and_does_not_leak_into_the_next_event():
    assert parse(b"event: ping\n\ndata: x\n\n", 3) == [SSEvent("x")]


def test_an_event_is_delivered_as_soon_as_its_blank_line_arrives():
    parser = SSEParser()
    assert parser.feed(b"data: x\r\n\r") == [SSEvent("x")]
    assert parser.feed(b"\ndata: y\r\n\r\n") == [SSEvent("y")]
