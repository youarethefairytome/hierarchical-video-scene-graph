"""实际 Gradio 全页面切换回归，覆盖图清除、历史隔离、播放器及查询。"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gradio_client import Client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from scene_fixtures import scene_workspace
from gradio_app import build_demo


# 固定评测集场景包（processed/navqa_seq0/scene_bundle.json）体积大、不随仓库分发（见 .gitignore）。
# 缺少该产物时「算法比较」表为空，依赖它的断言无法成立；此处显式「跳过」而不是「失败」，
# 使新克隆和 CI 上的 `pytest -q` 结果依然可信；补齐产物后本用例自动恢复执行。
_BENCHMARK_BUNDLE = ROOT / "processed" / "navqa_seq0" / "scene_bundle.json"
requires_benchmark_bundle = unittest.skipUnless(
    _BENCHMARK_BUNDLE.is_file(),
    f"需要固定评测集场景包（未随仓库分发）: {_BENCHMARK_BUNDLE}",
)


class GlobalVideoUITest(unittest.TestCase):
    @requires_benchmark_bundle
    def test_switch_updates_every_tab_and_clears_previous_data(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = scene_workspace(Path(folder))
            saved = workspace.save(workspace.video("processed"),
                                   {"summary": "processed video summary", "entities": [], "events": []}, "imported")
            demo = build_demo(workspace)
            selectors = [c for c in demo.config["components"] if c["props"].get("elem_id") == "active-video"]
            self.assertEqual(len(selectors), 1)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            try:
                demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True,
                            quiet=True, inbrowser=False)
                client = Client(f"http://127.0.0.1:{port}", verbose=False)
                dependency = next(d for d in demo.config["dependencies"] if d.get("api_name") == "select_scene")
                components = {c["id"]: c for c in demo.config["components"]}
                visible_outputs = [components[i] for i in dependency["outputs"] if not components[i].get("skip_api")]

                def switch(video_id):
                    values = client.predict(video_id, api_name="/select_scene")
                    self.assertEqual(len(values), len(visible_outputs))
                    return list(zip(visible_outputs, values))

                def value(outputs, label):
                    return next(v for c, v in outputs if c["props"].get("label") == label)

                def graphs(outputs):
                    return [json.loads(v) for c, v in outputs if c["type"] == "html" and isinstance(v, str) and v.startswith('{"')]

                processed = switch("processed")
                self.assertEqual(value(processed, "历史记录")["value"], saved["id"])
                self.assertTrue(all(g["video_id"] == "processed" and g["nodes"] for g in graphs(processed)))
                videos = [v for c, v in processed if c["type"] == "video"]
                self.assertTrue(all("processed.mp4" in str(v) for v in videos))
                algorithm_table = value(processed, "CODa NAVQA seq0 全序列算法对比（固定评测集）")
                self.assertEqual(algorithm_table["data"][0][0], "Hungarian + 层次上下文")
                tab_labels = [c["props"].get("label") for c, _ in processed]
                self.assertIn("当前视频的关联消融", tab_labels)
                self.assertIn("CODa NAVQA seq0 全序列算法对比（固定评测集）", tab_labels)
                self.assertEqual(algorithm_table["data"][0][1], 801)
                self.assertTrue(client.predict("processed", "fixture_object", "实体", api_name="/do_search")["data"])

                nodes = client.predict("processed", "", "entity", 1, api_name="/browse_video_nodes")
                self.assertEqual(nodes[0]["data"][0][0], "track_fixture")
                detail = client.predict("processed", "frame:11", 0, api_name="/inspect_video_node")
                self.assertEqual(detail[0]["seconds"], 1.1)
                self.assertEqual(detail[0]["record"]["frame_id"], 11)
                sent = []

                def answer(endpoint, key, payload):
                    sent.append(payload)
                    if "tools" in payload:
                        message = {"tool_calls": [{"id": "nodes", "type": "function", "function": {
                            "name": "search_graph", "arguments": '{"query":"","kind":"entity"}'}}]}
                    else:
                        message = {"content": json.dumps({"answer": "fixture answer", "node_ids": ["track_fixture"]})}
                    return {"choices": [{"message": message}]}

                with patch("video_hsg.question_answering.request_analysis", side_effect=answer):
                    chat = client.predict("processed", "what is here?", "https://fixture.invalid/v1",
                                          "fixture-key", "text-model", 1, 0, api_name="/ask_video_question")
                self.assertIn("fixture answer", json.dumps(chat[0]))
                self.assertIn("processed video summary", sent[-1]["messages"][1]["content"])
                self.assertEqual(len(sent), 2)

                pending = switch("pending")
                self.assertIsNone(value(pending, "历史记录")["value"])
                self.assertEqual(value(pending, "查询结果（点击一行跳到起始帧）")["data"], [])
                self.assertEqual(value(pending, "当前视频的关联消融")["data"], [])
                self.assertEqual(
                    value(pending, "CODa NAVQA seq0 全序列算法对比（固定评测集）")["data"][0][1],
                    801,
                )
                self.assertEqual(value(pending, "当前视频问答"), [])
                self.assertEqual(value(pending, "全视频节点列表（点击一行查看详情）")["data"], [])
                self.assertEqual(value(pending, "节点属性、部件及相邻关系"), {})
                self.assertFalse(value(pending, "显示当前视频的识别框")["interactive"])
                self.assertEqual(value(pending, "采样 / 预览帧")["value"], 0)
                self.assertFalse(value(pending, "播放"))
                self.assertTrue(all(g["video_id"] == "pending" and not g["nodes"] for g in graphs(pending)))
                self.assertTrue(all(v is None for c, v in pending if c["props"].get("label") in
                                    ("当前视频的轨迹时间线", "ClipGraph", "VideoGraph")))
                self.assertTrue(all("pending.mp4" in str(v) for c, v in pending if c["type"] == "video"))
                self.assertEqual(client.predict("pending", "fixture_object", "实体", api_name="/do_search")["data"], [])
                refreshed = client.predict("pending", 2, False, True, False, api_name="/refresh")
                self.assertIn("pending", refreshed[0])
                self.assertEqual(json.loads(refreshed[2])["nodes"], [])
                self.assertIsNone(refreshed[3])

                # 第二个浏览器会话查图不改变第一个请求所依赖的视频来源。
                second = Client(f"http://127.0.0.1:{port}", verbose=False)
                self.assertTrue(second.predict("processed", "fixture_object", "实体", api_name="/do_search")["data"])
                self.assertEqual(client.predict("pending", "fixture_object", "实体", api_name="/do_search")["data"], [])
                restored = switch("processed")
                self.assertEqual(value(restored, "历史记录")["value"], saved["id"])
                self.assertTrue(all(g["nodes"] for g in graphs(restored)))
            finally:
                demo.close()


if __name__ == "__main__":
    unittest.main()
