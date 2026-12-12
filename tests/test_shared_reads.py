"""Readers of immutable results must not prevent their owner removing the files."""

from interactionbench.files import shared_read


def test_open_result_remains_readable_when_the_owner_removes_it(tmp_path):
    path = tmp_path / "research result with spaces.json"
    contents = b'{"complete":true}\n'
    path.write_bytes(contents)
    with shared_read(path) as stream:
        path.unlink()
        assert not path.exists()
        assert stream.read() == contents
