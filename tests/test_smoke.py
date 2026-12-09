import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_utils_and_device_resolution():
    from toolbench.utils import change_name, resolve_device, standardize, standardize_category

    assert standardize("Olato Quotes") == "olato_quotes"
    assert change_name("id") == "is_id"
    assert standardize_category("Artificial Intelligence/Machine Learning") == "Artificial_Intelligence_Machine_Learning"

    resolved = resolve_device("cuda")
    if torch.cuda.is_available():
        assert resolved == "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        assert resolved == "mps"
    else:
        assert resolved == "cpu"


def test_rapidapi_import_without_extra_pythonpath():
    from toolbench.inference.Downstream_tasks.rapidapi import pipeline_runner

    assert pipeline_runner is not None


def test_dfs_and_single_chain_execution():
    from toolbench.inference.Algorithms.DFS import DFS_tree_search
    from toolbench.inference.Algorithms.single_chain import single_chain

    class MockEnv:
        def __init__(self):
            self.input_description = "Get hello world greeting"
            self.task_description = "Use tools to greet."
            self.functions = [
                {"name": "get_hello_world", "description": "Return hello world", "parameters": {"type": "object", "properties": {}}},
                {"name": "Finish", "description": "Finish task", "parameters": {"type": "object", "properties": {}}},
            ]
            self.success = 0

        def check_success(self):
            return self.success

        def restart(self):
            self.success = 0

        def get_score(self):
            return 0.0

        def to_json(self):
            return {}

        def step(self, action_name="", action_input=""):
            if action_name == "Finish":
                self.success = 1
                return '{"response": "successfully giving the final answer."}', 3
            if action_name == "get_hello_world":
                return "hello world", 0
            return "unknown", 1

    class MockLLM:
        def __init__(self):
            self.msgs = []
            self.calls = 0

        def change_messages(self, m):
            self.msgs = list(m)

        def add_message(self, m):
            self.msgs.append(m)

        def display_conversation(self):
            pass

        def parse(self, functions, process_id=0, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"role": "assistant", "content": "Calling tool", "function_call": {"name": "get_hello_world", "arguments": "{}"}}, 0, 10
            return {
                "role": "assistant",
                "content": "Done",
                "function_call": {"name": "Finish", "arguments": '{"return_type": "give_answer", "final_answer": "hello world"}'},
            }, 0, 10

    dfs = DFS_tree_search(MockLLM(), MockEnv())
    dfs.start(single_chain_max_step=5, tree_beam_size=1, max_query_count=10, answer=1, with_filter=False)
    out_dfs = dfs.to_json(answer=True, process=True)
    assert out_dfs["win"] is True
    assert out_dfs["answer_generation"]["valid_data"] is True

    cot = single_chain(MockLLM(), MockEnv())
    cot.start(single_chain_max_step=5, pass_at=1, answer=1)
    out_cot = cot.to_json(answer=True, process=True)
    assert out_cot["win"] is True
    assert out_cot["answer_generation"]["valid_data"] is True


def test_server_get_rapidapi_response_custom_tool(tmp_path, monkeypatch):
    from toolbench.inference.server import get_rapidapi_response

    tool_dir = tmp_path / "mock_tools" / "Customized" / "echo_tool"
    tool_dir.mkdir(parents=True)
    (tmp_path / "mock_tools" / "__init__.py").write_text("")
    (tmp_path / "mock_tools" / "Customized" / "__init__.py").write_text("")
    (tool_dir / "__init__.py").write_text("")
    (tool_dir / "api.py").write_text("def echo_msg(text='hi'):\n    return {'echo': text}\n")

    monkeypatch.syspath_prepend(str(tmp_path))

    res = get_rapidapi_response(
        {
            "category": "Customized",
            "tool_name": "echo tool",
            "api_name": "echo_msg",
            "tool_input": json.dumps({"text": 'hello "world"\nline2'}),
            "strip": "truncate",
            "rapidapi_key": "",
        },
        api_customization=True,
        tools_root="mock_tools",
        schema_root=str(tmp_path),
    )
    assert res["error"] == ""
    assert 'hello "world"' in res["response"]


def test_preprocess_toolllama_data(tmp_path):
    out_file = tmp_path / "g1_preprocessed.json"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run(
        [
            sys.executable,
            "preprocess/preprocess_toolllama_data.py",
            "--tool_data_dir",
            "data_example/answer/G1_answer",
            "--method",
            "DFS_woFilter_w2",
            "--output_file",
            str(out_file),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Preprocessing done." in proc.stdout
    data = json.loads(out_file.read_text())
    assert len(data) == 16
    assert "conversations" in data[0]


def test_preprocess_retriever_data(tmp_path):
    queries = json.loads((REPO_ROOT / "data_example/instruction/G1_query.json").read_text())
    idx_file = tmp_path / "test_idx.json"
    idx_file.write_text(json.dumps({str(item.get("query_id", i)): 1 for i, item in enumerate(queries[:2])}))
    out_dir = tmp_path / "ret_out"

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    subprocess.run(
        [
            sys.executable,
            "preprocess/preprocess_retriever_data.py",
            "--query_file",
            "data_example/instruction/G1_query.json",
            "--index_file",
            str(idx_file),
            "--dataset_name",
            "G1",
            "--output_dir",
            str(out_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for expected in ["corpus.tsv", "train.json", "test.json", "qrels.train.tsv", "qrels.test.tsv"]:
        assert (out_dir / expected).exists()


def test_tooleval_convert_to_answer_format(tmp_path):
    out_file = tmp_path / "g1_converted.json"
    subprocess.run(
        [
            sys.executable,
            "convert_to_answer_format.py",
            "--answer_dir",
            "../../data_example/answer/G1_answer",
            "--method",
            "DFS_woFilter_w2",
            "--output",
            str(out_file),
        ],
        cwd=REPO_ROOT / "toolbench/tooleval",
        capture_output=True,
        text=True,
        check=True,
    )
    converted = json.loads(out_file.read_text())
    assert set(converted.keys()) == {"11", "69", "57", "59", "10"}


def test_tooleval_openai_pool_validation(monkeypatch):
    tooleval_dir = str(REPO_ROOT / "toolbench/tooleval")
    monkeypatch.syspath_prepend(tooleval_dir)
    monkeypatch.delenv("API_POOL_FILE", raising=False)
    monkeypatch.delenv("OPENAI_KEY", raising=False)

    from evaluators.registered_cls.utils import OpenaiPoolRequest

    opr = OpenaiPoolRequest(None)
    with pytest.raises(ValueError, match="No OpenAI API credentials configured"):
        opr.request(messages=[{"role": "user", "content": "hi"}])


def test_openai_compat_wrappers(monkeypatch):
    import openai
    from toolbench.utils import openai_chat_completion, openai_completion

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def model_dump(self):
            return self._payload

    if hasattr(openai, "OpenAI"):
        class FakeClient:
            def __init__(self, api_key=None):
                self.api_key = api_key
                self.chat = type("Chat", (), {"completions": type("C", (), {"create": lambda **kw: FakeResponse({"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"total_tokens": 5}})})()})()
                self.completions = type("Comp", (), {"create": lambda **kw: FakeResponse({"choices": [{"text": "ok"}], "usage": {"total_tokens": 3}})})()

        monkeypatch.setattr(openai, "OpenAI", FakeClient)
    else:
        monkeypatch.setattr(openai.ChatCompletion, "create", lambda **kw: {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {"total_tokens": 5}})
        monkeypatch.setattr(openai.Completion, "create", lambda **kw: {"choices": [{"text": "ok"}], "usage": {"total_tokens": 3}})

    chat_res = openai_chat_completion("test-key", model="gpt-3.5-turbo", messages=[{"role": "user", "content": "hi"}])
    assert chat_res["usage"]["total_tokens"] == 5

    comp_res = openai_completion("test-key", engine="text-davinci-003", prompt="hi")
    assert comp_res["usage"]["total_tokens"] == 3

