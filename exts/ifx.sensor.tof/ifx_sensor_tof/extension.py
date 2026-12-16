# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Extension entry point: registers the sensor window in the Isaac Sim menu."""

import asyncio

import omni.ext
import omni.kit.actions.core
import omni.kit.app
import omni.ui as ui
from omni.kit.menu.utils import add_menu_items, remove_menu_items

from isaacsim.gui.components.menu import MenuItemDescription

from . import debug
from .sensor_window import SensorWindow
from .sensors import SensorManager

_EXTENSION_NAME = "IFX iToF Sensors"


class Extension(omni.ext.IExt):
    """Owns the sensor manager and window for the lifetime of the extension."""

    def on_startup(self, ext_id: str):
        debug.enable()
        self.ext_id = ext_id
        self._manager = SensorManager()
        self._window = SensorWindow(_EXTENSION_NAME, self._manager)
        self._manager.enable_timeline_control()

        action_registry = omni.kit.actions.core.get_action_registry()
        action_registry.register_action(
            ext_id,
            f"CreateUIExtension:{_EXTENSION_NAME}",
            self._window.toggle,
            description=f"Open {_EXTENSION_NAME} window",
        )
        self._menu_items = [
            MenuItemDescription(
                name=_EXTENSION_NAME,
                onclick_action=(ext_id, f"CreateUIExtension:{_EXTENSION_NAME}"),
            ),
        ]
        add_menu_items(self._menu_items, _EXTENSION_NAME)

        self._window.toggle()
        self._dock_task = asyncio.ensure_future(self._dock())

    def on_shutdown(self):
        if getattr(self, "_dock_task", None) is not None:
            self._dock_task.cancel()
            self._dock_task = None
        if getattr(self, "_menu_items", None):
            remove_menu_items(self._menu_items, _EXTENSION_NAME)
            self._menu_items = None

        action_registry = omni.kit.actions.core.get_action_registry()
        if hasattr(self, "ext_id"):
            action_registry.deregister_action(
                self.ext_id, f"CreateUIExtension:{_EXTENSION_NAME}")

        if getattr(self, "_manager", None) is not None:
            self._manager.close()
            self._manager = None
        if getattr(self, "_window", None) is not None:
            self._window.destroy()
            self._window = None
        debug.disable()

    async def _dock(self):
        await omni.kit.app.get_app().next_update_async()
        viewport = ui.Workspace.get_window("Viewport")
        window = ui.Workspace.get_window(_EXTENSION_NAME)
        if viewport is not None and window is not None:
            window.dock_in(viewport, ui.DockPosition.LEFT, 0.3)
