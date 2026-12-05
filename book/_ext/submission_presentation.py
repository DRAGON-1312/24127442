"""Fold long Tabular diagnostics using MyST-NB's native HTML details renderer.

Only the build-time document tree is annotated. Notebook source, metadata,
execution counts and saved output payloads remain unchanged.
"""
from docutils import nodes
from sphinx.errors import ExtensionError
from sphinx.transforms.post_transforms import SphinxPostTransform


# Notebook cell index -> saved execution count. These cells print the run-mode
# message, progress logs or long diagnostic streams/tables. None contains a
# figure; their code inputs stay visible and their outputs remain expandable.
DIAGNOSTICS = {0: 1, 2: 2, 17: 7, 20: 8, 22: 9, 31: 13, 34: 14, 44: 18, 47: 19, 54: 21, 66: 27}


class FoldTabularDiagnostics(SphinxPostTransform):
    # MyST-NB's native HideInputCells transform runs at priority 199.
    default_priority = 198
    formats = ("html",)

    def run(self, **kwargs):
        if self.env.docname != "02_preprocessing_tabular":
            return
        found = set()
        for cell in self.document.findall(nodes.container):
            index = cell.get("cell_index")
            if cell.get("nb_element") != "cell_code" or index not in DIAGNOSTICS:
                continue
            if cell.get("exec_count") != DIAGNOSTICS[index] or not any(
                child.get("nb_element") == "cell_code_output" for child in cell.children
            ):
                raise ExtensionError(f"Unexpected Tabular diagnostic cell: {index}")
            cell["hide_mode"] = "output"
            cell["prompt_show"] = "Show detailed diagnostic output"
            cell["prompt_hide"] = "Hide detailed diagnostic output"
            cell["classes"].append("submission-diagnostic-cell")
            cell["ids"].append(f"tabular-diagnostic-{index}")
            found.add(index)
        if found != set(DIAGNOSTICS):
            raise ExtensionError(f"Missing Tabular diagnostic cells: {set(DIAGNOSTICS) - found}")


def setup(app):
    app.add_post_transform(FoldTabularDiagnostics)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
