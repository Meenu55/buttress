"""Unit tests for server contract management and buttress.toml disk persistence."""

from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]
import json
from pathlib import Path

import pytest

from buttress.api.project import Project
from buttress.server.api.handlers import register_api_routes
from buttress.server.router import Request, Response, Router


@pytest.fixture
def temp_project(tmp_path: Path) -> Project:
    cfg_file = tmp_path / "buttress.toml"
    cfg_file.write_text("""
source_roots = ["src"]
project_packages = ["app"]

[[contracts]]
name = "InitialContract"
type = "forbidden"
source_modules = ["app.presentation"]
forbidden_modules = ["app.data"]
severity = "error"
""")
    return Project.open(root=tmp_path, config=cfg_file)


class TestServerContractPersistence:
    """Validate that API contract endpoints mutate and atomically persist to buttress.toml."""

    def test_post_contract_persists_to_disk(self, temp_project: Project, tmp_path: Path) -> None:
        router = Router()
        register_api_routes(router, temp_project)

        req_body = {
            "name": "NewLayersContract",
            "type": "layers",
            "layers": ["presentation", "domain", "data"],
            "containers": ["app"],
            "closed": True,
            "severity": "error",
            "description": "Enforce strict layered architecture",
        }

        req_bytes = json.dumps(req_body).encode("utf-8")
        req = Request(
            method="POST",
            path="/api/v1/contracts",
            query_params={},
            headers={"Content-Type": "application/json"},
            body_bytes=req_bytes,
            path_params={},
        )
        res = router.dispatch(req)
        assert res.status_code == 201

        # Check in-memory configuration
        names = [c["name"] for c in temp_project.config.contracts]
        assert "NewLayersContract" in names

        # Check real on-disk TOML file
        cfg_file = tmp_path / "buttress.toml"
        assert cfg_file.is_file()
        on_disk_data = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        disk_contracts = on_disk_data.get("contracts", [])
        disk_names = [c["name"] for c in disk_contracts]
        assert "NewLayersContract" in disk_names

        saved_contract = next(c for c in disk_contracts if c["name"] == "NewLayersContract")
        assert saved_contract["layers"] == ["presentation", "domain", "data"]
        assert saved_contract["closed"] is True
        assert saved_contract["containers"] == ["app"]

    def test_delete_contract_persists_to_disk(self, temp_project: Project, tmp_path: Path) -> None:
        router = Router()
        register_api_routes(router, temp_project)

        req = Request(
            method="DELETE",
            path="/api/v1/contracts/InitialContract",
            query_params={},
            headers={},
            body_bytes=b"",
            path_params={},
        )
        res = router.dispatch(req)
        assert res.status_code == 200

        # Check in-memory
        names = [c["name"] for c in temp_project.config.contracts]
        assert "InitialContract" not in names

        # Check on-disk TOML file
        cfg_file = tmp_path / "buttress.toml"
        on_disk_data = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        disk_contracts = on_disk_data.get("contracts", [])
        disk_names = [c["name"] for c in disk_contracts]
        assert "InitialContract" not in disk_names


def _dispatch_contract(
    project: Project,
    method: str,
    path: str,
    body: dict[str, object] | None = None,
) -> Response:
    router = Router()
    register_api_routes(router, project)
    return router.dispatch(
        Request(
            method=method,
            path=path,
            query_params={},
            headers={"Content-Type": "application/json"},
            body_bytes=json.dumps(body or {}).encode("utf-8"),
            path_params={},
        )
    )


def _disk_contract(tmp_path: Path, name: str) -> dict[str, object]:
    data = tomllib.loads((tmp_path / "buttress.toml").read_text(encoding="utf-8"))
    return next(c for c in data["contracts"] if c["name"] == name)


class TestAdvancedLayersContractPersistence:
    """Advanced layers/ignore fields round-trip through the contract API and TOML."""

    def test_dimensions_only_contract_round_trip_and_clearing(
        self, temp_project: Project, tmp_path: Path
    ) -> None:
        payload: dict[str, object] = {
            "name": "AdvancedLayers",
            "type": "layers",
            "severity": "error",
            "description": "Multi-dimensional layering",
            "containers": ["app"],
            "optional_layers": ["web"],
            "exhaustive": True,
            "exhaustive_ignores": ["legacy", "app.generated.*"],
            "dimensions": [
                {
                    "name": "technical",
                    "layers": ["web", ["services", "workers"], "domain"],
                    "containers": ["app"],
                    "optional_layers": ["web"],
                    "exhaustive": True,
                    "exhaustive_ignores": ["legacy"],
                    "closed": True,
                },
                {
                    "name": "domain",
                    "layers": ["billing", "identity"],
                },
            ],
            "ignore_imports": ["app.legacy -> app.db", "app.generated.*"],
            "unmatched_ignore_severity": "hint",
        }
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 201

        saved = _disk_contract(tmp_path, "AdvancedLayers")
        assert "layers" not in saved
        assert saved["dimensions"] == payload["dimensions"]
        assert saved["optional_layers"] == ["web"]
        assert saved["exhaustive_ignores"] == ["legacy", "app.generated.*"]
        assert saved["ignore_imports"] == payload["ignore_imports"]
        assert saved["unmatched_ignore_severity"] == "hint"

        # Reload from disk and confirm the API returns the same advanced values.
        reloaded = Project.open(root=tmp_path, config=tmp_path / "buttress.toml")
        get_res = _dispatch_contract(reloaded, "GET", "/api/v1/contracts/AdvancedLayers")
        assert get_res.status_code == 200
        returned = json.loads(get_res.body)
        assert returned["dimensions"] == payload["dimensions"]
        assert "layers" not in returned

        # Clearing optional fields removes them instead of writing empty arrays.
        cleared: dict[str, object] = {
            "name": "AdvancedLayers",
            "type": "layers",
            "severity": "error",
            "description": "Plain layering again",
            "layers": ["web", "domain"],
        }
        put_res = _dispatch_contract(
            reloaded, "PUT", "/api/v1/contracts/AdvancedLayers", cleared
        )
        assert put_res.status_code == 200
        saved_after_clear = _disk_contract(tmp_path, "AdvancedLayers")
        assert saved_after_clear["layers"] == ["web", "domain"]
        for field in (
            "containers",
            "optional_layers",
            "exhaustive",
            "exhaustive_ignores",
            "dimensions",
            "ignore_imports",
            "unmatched_ignore_severity",
        ):
            assert field not in saved_after_clear

    def test_dict_dimensions_and_ignore_fields_on_forbidden(
        self, temp_project: Project, tmp_path: Path
    ) -> None:
        payload: dict[str, object] = {
            "name": "DictDimensions",
            "type": "layers",
            "severity": "warning",
            "dimensions": {
                "technical": ["web", "domain"],
                "domain": {
                    "layers": ["billing", "identity"],
                    "optional_layers": ["billing"],
                    "exhaustive_ignores": ["shared.*"],
                },
            },
        }
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 201
        saved = _disk_contract(tmp_path, "DictDimensions")
        assert saved["dimensions"] == payload["dimensions"]
        assert "layers" not in saved

        forbidden: dict[str, object] = {
            "name": "ForbiddenWithIgnores",
            "type": "forbidden",
            "severity": "error",
            "source_modules": ["app.domain"],
            "forbidden_modules": ["app.web"],
            "ignore_imports": ["app.domain.legacy -> app.web.schemas"],
            "unmatched_ignore_severity": "error",
        }
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", forbidden)
        assert res.status_code == 201
        saved_forbidden = _disk_contract(tmp_path, "ForbiddenWithIgnores")
        assert saved_forbidden["ignore_imports"] == forbidden["ignore_imports"]
        assert saved_forbidden["unmatched_ignore_severity"] == "error"

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "name": "EmptyDimensionName",
                "type": "layers",
                "dimensions": [{"name": "", "layers": ["web", "domain"]}],
            },
            {
                "name": "DuplicateDimension",
                "type": "layers",
                "dimensions": [
                    {"name": "technical", "layers": ["web", "domain"]},
                    {"name": "technical", "layers": ["api", "core"]},
                ],
            },
            {
                "name": "ShortDimension",
                "type": "layers",
                "dimensions": [{"name": "technical", "layers": ["web"]}],
            },
            {
                "name": "DuplicateLayers",
                "type": "layers",
                "layers": ["web", "web"],
            },
            {
                "name": "DuplicateOptional",
                "type": "layers",
                "layers": ["web", "domain"],
                "optional_layers": ["web", "web"],
            },
            {
                "name": "BlankExhaustiveIgnore",
                "type": "layers",
                "layers": ["web", "domain"],
                "exhaustive_ignores": [""],
            },
            {
                "name": "InvalidIgnore",
                "type": "layers",
                "layers": ["web", "domain"],
                "ignore_imports": ["app.web ->"],
            },
            {
                "name": "InvalidUnmatchedSeverity",
                "type": "layers",
                "layers": ["web", "domain"],
                "ignore_imports": ["app.web -> app.db"],
                "unmatched_ignore_severity": "fatal",
            },
        ],
    )
    def test_invalid_advanced_contracts_are_rejected(
        self, temp_project: Project, payload: dict[str, object]
    ) -> None:
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 400
        assert payload["name"] not in [c["name"] for c in temp_project.config.contracts]

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "name": "MissingDimensionName",
                "type": "layers",
                "dimensions": [{"layers": ["web", "domain"]}],
            },
            {
                "name": "WhitespaceDimensionName",
                "type": "layers",
                "dimensions": [{"name": "   ", "layers": ["web", "domain"]}],
            },
            {
                "name": "WhitespaceDuplicateLayers",
                "type": "layers",
                "layers": ["web", " web "],
            },
            {
                "name": "WhitespaceDuplicateListDimensions",
                "type": "layers",
                "dimensions": [
                    {"name": "technical", "layers": ["web", "domain"]},
                    {"name": " technical ", "layers": ["api", "core"]},
                ],
            },
            {
                "name": "WhitespaceDuplicateDictDimensions",
                "type": "layers",
                "dimensions": {
                    "technical": ["web", "domain"],
                    " technical ": ["api", "core"],
                },
            },
        ],
    )
    def test_missing_dim_name_and_normalized_duplicates_rejected(
        self, temp_project: Project, payload: dict[str, object]
    ) -> None:
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 400
        assert payload["name"] not in [c["name"] for c in temp_project.config.contracts]

    def test_layers_contract_config_accepts_all_dimension_representations(self) -> None:
        from buttress.configuration.models import LayersContractConfig

        dict_of_lists = LayersContractConfig.model_validate(
            {
                "name": "DictLists",
                "type": "layers",
                "dimensions": {"technical": ["web", ["services", "workers"], "domain"]},
            }
        )
        assert dict_of_lists.dimensions is not None

        dict_of_dicts = LayersContractConfig.model_validate(
            {
                "name": "DictOpts",
                "type": "layers",
                "dimensions": {
                    "technical": ["web", "domain"],
                    "domain": {
                        "layers": ["billing", "identity"],
                        "containers": ["app"],
                        "optional_layers": ["billing"],
                        "exhaustive": True,
                        "exhaustive_ignores": ["shared.*"],
                        "closed": True,
                    },
                },
            }
        )
        assert isinstance(dict_of_dicts.dimensions, dict)

        list_form = LayersContractConfig.model_validate(
            {
                "name": "ListDims",
                "type": "layers",
                "dimensions": [
                    {
                        "name": "technical",
                        "layers": ["web", ["services", "workers"], "domain"],
                        "closed": True,
                    }
                ],
            }
        )
        assert isinstance(list_form.dimensions, list)

    def test_registry_metadata_includes_ignore_fields_consistently(self) -> None:
        from buttress.contracts.registry import ContractRegistry

        registry = ContractRegistry()
        for c_type in (
            "forbidden",
            "protected",
            "layers",
            "independence",
            "acyclic_siblings",
            "module_policy",
            "public_interface",
            "custom",
            "declarative",
        ):
            meta = registry.get_metadata(c_type)
            assert meta is not None
            assert "ignore_imports" in meta.optional_fields
            assert "unmatched_ignore_severity" in meta.optional_fields

    @pytest.mark.parametrize("kind", ["public_interface", "module_policy"])
    @pytest.mark.parametrize("field", ["ignore_imports", "unmatched_ignore_severity"])
    def test_invalid_ignore_fields_rejected(self, kind: str, field: str) -> None:
        from buttress.configuration.models import ButtressConfig
        from buttress.configuration.validator import validate_configuration_semantics
        from buttress.domain.exceptions import ConflictingConfigurationError

        contract: dict[str, object] = {"name": "Boundary", "type": kind}
        if kind == "public_interface":
            contract.update(module_path="app.api", public_interface=["Foo"])
        contract[field] = ["custom syntax"] if field == "ignore_imports" else "custom_level"
        with pytest.raises(ConflictingConfigurationError, match=field):
            validate_configuration_semantics(ButtressConfig(contracts=[contract]))

    def test_ignore_fields_not_rejected_on_plugin_contract_types(self) -> None:
        from buttress.configuration.models import ButtressConfig
        from buttress.configuration.validator import validate_configuration_semantics
        from buttress.contracts.public_interface import PublicInterfaceContract
        from buttress.contracts.registry import ContractRegistry

        registry = ContractRegistry()
        registry.register("plugin_rule", PublicInterfaceContract)
        cfg = ButtressConfig(
            contracts=[
                {
                    "name": "Plugin",
                    "type": "plugin_rule",
                    "ignore_imports": ["custom syntax"],
                    "unmatched_ignore_severity": "custom_level",
                }
            ]
        )
        validate_configuration_semantics(cfg, registry=registry)

    def test_pyproject_toml_round_trip_and_real_evaluation(self, tmp_path: Path) -> None:
        files = {
            "src/app/__init__.py": "",
            "src/app/web/__init__.py": "",
            "src/app/web/api.py": "from app.services import svc\n",
            "src/app/web/skip.py": "from app.domain import dom\n",
            "src/app/services/__init__.py": "",
            "src/app/services/svc.py": "from app.workers import w\nfrom app.domain import dom\n",
            "src/app/workers/__init__.py": "",
            "src/app/workers/w.py": "from app.domain import dom\n",
            "src/app/domain/__init__.py": "",
            "src/app/domain/dom.py": "X = 1\n",
            "src/app/domain/bad.py": "from app.web import api\n",
            "src/app/legacy/__init__.py": "",
            "src/app/legacy/old.py": "from app.web import api\n",
        }
        for rel, content in files.items():
            target = tmp_path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        pyproject_path = tmp_path / "pyproject.toml"
        pyproject_path.write_text(
            '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
            '[tool.buttress]\nsource_roots = ["src"]\nproject_packages = ["app"]\n',
            encoding="utf-8",
        )

        project = Project.open(root=tmp_path, config=pyproject_path)
        payload: dict[str, object] = {
            "name": "PyProjectMultiDim",
            "type": "layers",
            "dimensions": [
                {
                    "name": "technical",
                    "layers": ["web", ["services", "workers"], "domain", "optional_missing"],
                    "containers": ["app"],
                    "optional_layers": ["optional_missing"],
                    "exhaustive": True,
                    "exhaustive_ignores": ["legacy"],
                    "closed": True,
                }
            ],
            "ignore_imports": ["app.domain.bad -> app.web.api", "app.nonexistent -> app.other"],
            "unmatched_ignore_severity": "hint",
        }
        res = _dispatch_contract(project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 201

        saved_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        saved_contract = saved_data["tool"]["buttress"]["contracts"][0]
        assert "layers" not in saved_contract
        assert saved_contract["dimensions"] == payload["dimensions"]
        assert saved_contract["unmatched_ignore_severity"] == "hint"

        reloaded = Project.open(root=tmp_path, config=pyproject_path)
        reloaded.scan(force=True)
        active, _, _ = reloaded.check()
        by_id = {f.id: f for f in active}

        # Closed-layer jump (web.skip -> domain.dom) is reported as error.
        assert "layer_closed_technical_app.web.skip_app.domain.dom" in by_id
        assert by_id["layer_closed_technical_app.web.skip_app.domain.dom"].severity.value == "error"
        # Ignored upward import (domain.bad -> web.api) is suppressed.
        assert "layer_upward_technical_app.domain.bad_app.web.api" not in by_id
        # Unmatched ignore uses configured severity 'hint'.
        assert "unmatched_ignore_app.nonexistent -> app.other" in by_id
        assert by_id["unmatched_ignore_app.nonexistent -> app.other"].severity.value == "hint"
        # Optional missing layer and exhaustive-ignored package produce no findings.
        assert not any("optional_missing" in fid for fid in by_id)
        assert not any("unassigned_layer" in fid for fid in by_id)

    def test_project_and_contracts_endpoints_report_active_config_file(
        self, temp_project: Project, tmp_path: Path
    ) -> None:
        proj_res = _dispatch_contract(temp_project, "GET", "/api/v1/project")
        assert proj_res.status_code == 200
        proj_body = json.loads(proj_res.body)
        assert proj_body["config_file"] == "buttress.toml"
        assert Path(proj_body["config_path"]).name == "buttress.toml"

        contracts_res = _dispatch_contract(temp_project, "GET", "/api/v1/contracts")
        assert contracts_res.status_code == 200
        contracts_body = json.loads(contracts_res.body)
        assert contracts_body["config_file"] == "buttress.toml"
        assert Path(contracts_body["config_path"]).name == "buttress.toml"

        py_root = tmp_path / "pyproject_site"
        py_pkg = py_root / "src" / "pkg"
        py_pkg.mkdir(parents=True)
        (py_pkg / "__init__.py").write_text("", encoding="utf-8")
        py_cfg = py_root / "pyproject.toml"
        py_cfg.write_text(
            '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
            '[tool.buttress]\nsource_roots = ["src"]\nproject_packages = ["pkg"]\n',
            encoding="utf-8",
        )
        py_project = Project.open(root=py_root, config=py_cfg)
        py_proj_res = _dispatch_contract(py_project, "GET", "/api/v1/project")
        assert py_proj_res.status_code == 200
        assert json.loads(py_proj_res.body)["config_file"] == "pyproject.toml"

        py_contracts_res = _dispatch_contract(py_project, "GET", "/api/v1/contracts")
        assert py_contracts_res.status_code == 200
        py_contracts_body = json.loads(py_contracts_res.body)
        assert py_contracts_body["config_file"] == "pyproject.toml"
        assert Path(py_contracts_body["config_path"]) == py_cfg.resolve()
