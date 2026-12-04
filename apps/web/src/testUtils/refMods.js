// Driving the RefMod screens in tests: the studio's RefMods tab, the picker's Add list, the rows' More
// menus and the dataset image chooser.
import { click } from "./dom.js";

const buttonWith = (root, text) => [...root.querySelectorAll("button")].find((node) => node.textContent.includes(text));

// Opens the picker's Add list and returns its rows.
export async function openRefModList(picker) {
  const add = buttonWith(picker, "Add RefMod");
  if (add.getAttribute("aria-expanded") !== "true") await click(add);
  return [...picker.querySelectorAll(".lora-pick-row")];
}

export async function addRefMod(picker, name) {
  const rows = await openRefModList(picker);
  await click(rows.find((row) => row.querySelector("strong").textContent === name));
}

// Opens the overflow menu called `menu` and returns its items by text.
export async function openMenu(root, menu) {
  const button = [...root.querySelectorAll('button[aria-haspopup="menu"]')].find(
    (node) => (node.getAttribute("aria-label") ?? node.textContent.trim()) === menu,
  );
  if (button.getAttribute("aria-expanded") !== "true") await click(button);
  return new Map([...root.querySelectorAll('[role="menuitem"]')].map((item) => [item.textContent, item]));
}

export async function chooseMenuItem(root, menu, item) {
  await click((await openMenu(root, menu)).get(item));
}

// Opens a studio's RefMods settings tab, when the model has one.
export async function openRefModTab(root) {
  const tab = [...root.querySelectorAll('.studio-settings-tablist [role="tab"]')].find((node) => node.textContent.startsWith("RefMods"));
  if (tab && tab.getAttribute("aria-selected") !== "true") await click(tab);
  return tab;
}

// In the open dataset image chooser: click each named image, then confirm (or "Select all").
export async function chooseDatasetImages(names) {
  const dialog = document.querySelector(".refmod-items-modal");
  if (names === "all") await click(buttonWith(dialog, "Select all"));
  else {
    for (const name of names) {
      await click([...dialog.querySelectorAll('[role="option"]')].find((option) => option.textContent.includes(name)));
    }
  }
  await click([...dialog.querySelectorAll(".detail-actions button")].at(-1));
}
