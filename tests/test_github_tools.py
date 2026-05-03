"""Tests for GitHub URL parsing."""
import pytest
from src.tools.github_tools import parse_pr_url


def test_parse_standard_url():
    owner, repo, num = parse_pr_url("https://github.com/anthropics/claude-code/pull/42")
    assert (owner, repo, num) == ("anthropics", "claude-code", 42)


def test_parse_url_with_trailing_slash():
    owner, repo, num = parse_pr_url("https://github.com/owner/repo/pull/123/")
    assert (owner, repo, num) == ("owner", "repo", 123)


def test_parse_url_with_files_anchor():
    owner, repo, num = parse_pr_url("https://github.com/owner/repo/pull/5/files")
    assert num == 5


def test_invalid_url_raises():
    with pytest.raises(ValueError):
        parse_pr_url("https://example.com/not-a-pr")


def test_invalid_url_format():
    with pytest.raises(ValueError):
        parse_pr_url("https://github.com/owner/repo/issues/42")
