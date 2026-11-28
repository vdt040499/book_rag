from Scripts.vi_eval.check_flags import (
    cosine, find_nodes, is_error_text, is_noisy_name, load_graph_nodes, mean, node_name,
    strip_context_prefix, vi_ratio,
)


def test_vi_ratio_separates_languages():
    assert vi_ratio("Luật này quy định về dữ liệu và quyền của cá nhân") > 0.15
    assert vi_ratio("This law regulates data processing") < 0.02
    assert vi_ratio("") == 0.0


def test_find_nodes_in_nested_node_link_dump():
    dump = {"meta": 1, "graph": {"directed": False, "nodes": [{"id": "a"}, {"id": "b"}, "junk"], "links": []}}
    assert [n["id"] for n in find_nodes(dump)] == ["a", "b"]
    assert find_nodes({"x": [1, 2]}) == []


def test_node_name_prefers_entity_name():
    assert node_name({"id": "k", "entity_name": "Dữ liệu"}) == "Dữ liệu"
    assert node_name({"id": "k"}) == "k"
    assert node_name({}) == ""


def test_is_noisy_name():
    assert is_noisy_name("")
    assert is_noisy_name("từ " * 19)
    assert is_noisy_name("x" * 121)
    assert not is_noisy_name("Trung tâm dữ liệu quốc gia")


def test_load_graph_nodes_reads_all_graph_files(tmp_path):
    import json

    (tmp_path / "graph_data.json").write_text(json.dumps({"graph": {"nodes": [{"id": "a"}]}}), encoding="utf-8")
    (tmp_path / "graph_data_2.json").write_text(json.dumps({"nodes": [{"id": "b"}]}), encoding="utf-8")
    assert sorted(n["id"] for n in load_graph_nodes(tmp_path)) == ["a", "b"]


def test_cosine_and_mean():
    assert abs(cosine([1, 0], [1, 0]) - 1.0) < 1e-9
    assert abs(cosine([1, 0], [0, 1])) < 1e-9
    assert cosine([0, 0], [1, 1]) == 0.0
    assert mean([]) == 0.0 and mean([1, 3]) == 2


def test_is_error_text():
    assert is_error_text("Error: Failed to get completion after multiple retries")
    assert is_error_text("  error getting summary")
    assert not is_error_text("Phần này trình bày toàn văn Luật Dữ liệu")
    assert not is_error_text("")


def test_strip_context_prefix():
    text = "[Structure: A > B]\n[Context: tóm tắt]\nNội dung gốc\ndòng hai"
    assert strip_context_prefix(text) == "Nội dung gốc\ndòng hai"
    assert strip_context_prefix("[Structure: A]\nnội dung") == "nội dung"
    assert strip_context_prefix("không có tiền tố") == "không có tiền tố"
