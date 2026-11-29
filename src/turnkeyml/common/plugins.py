import importlib
import importlib.metadata
import importlib.util
import pkgutil

PLUGIN_PREFIX = "turnkeyml_plugin_"


def _plugin_names() -> list:
    # Modules found on sys.path, which covers regular installations
    names = {
        name for _, name, _ in pkgutil.iter_modules() if name.startswith(PLUGIN_PREFIX)
    }

    # Editable installations from setuptools can use an import hook instead of
    # a sys.path entry, which pkgutil cannot list. Their distribution metadata
    # still names their top-level packages.
    names.update(
        name
        for name in importlib.metadata.packages_distributions()
        if name.startswith(PLUGIN_PREFIX) and importlib.util.find_spec(name)
    )

    return sorted(names)


def discover():
    return {name: importlib.import_module(name) for name in _plugin_names()}
