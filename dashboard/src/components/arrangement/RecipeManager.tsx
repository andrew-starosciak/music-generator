import { useState, useRef, useEffect } from "react";
import { useRecipeStore } from "../../stores/recipeStore";
import type { CSSProperties } from "react";

const btnStyle: CSSProperties = {
  background: "var(--bg-tertiary)",
  border: "1px solid var(--border)",
  borderRadius: 4,
  color: "var(--text-primary)",
  padding: "4px 10px",
  fontSize: "0.65rem",
  fontWeight: 500,
  cursor: "pointer",
};

const accentBtn: CSSProperties = {
  ...btnStyle,
  background: "var(--accent-teal)",
  borderColor: "var(--accent-teal)",
  color: "#000",
  fontWeight: 600,
};

const overlayStyle: CSSProperties = {
  position: "fixed",
  inset: 0,
  background: "rgba(0,0,0,0.5)",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  zIndex: 100,
};

const dialogStyle: CSSProperties = {
  background: "var(--bg-primary)",
  border: "1px solid var(--border)",
  borderRadius: 8,
  padding: 20,
  minWidth: 320,
  maxWidth: 420,
  maxHeight: "60vh",
  display: "flex",
  flexDirection: "column",
  gap: 12,
};

const inputStyle: CSSProperties = {
  background: "var(--bg-tertiary)",
  border: "1px solid var(--border)",
  borderRadius: 4,
  color: "var(--text-primary)",
  padding: "6px 10px",
  fontSize: "0.75rem",
  outline: "none",
  width: "100%",
  boxSizing: "border-box",
};

const listItemStyle = (selected: boolean): CSSProperties => ({
  padding: "6px 10px",
  fontSize: "0.75rem",
  color: "var(--text-primary)",
  background: selected ? "var(--accent-purple)" : "var(--bg-tertiary)",
  borderRadius: 4,
  cursor: "pointer",
  display: "flex",
  justifyContent: "space-between",
  alignItems: "center",
});

const nameStyle: CSSProperties = {
  fontSize: "0.7rem",
  color: "var(--accent-teal)",
  fontWeight: 600,
  overflow: "hidden",
  textOverflow: "ellipsis",
  whiteSpace: "nowrap",
  maxWidth: 120,
};

type Dialog = "save" | "load" | null;

export default function RecipeManager() {
  const recipeName = useRecipeStore((s) => s.recipeName);
  const savedRecipes = useRecipeStore((s) => s.savedRecipes);
  const saveRecipe = useRecipeStore((s) => s.saveRecipe);
  const loadServerRecipe = useRecipeStore((s) => s.loadServerRecipe);
  const listRecipes = useRecipeStore((s) => s.listRecipes);
  const exportRecipe = useRecipeStore((s) => s.exportRecipe);
  const importRecipe = useRecipeStore((s) => s.importRecipe);
  const newRecipe = useRecipeStore((s) => s.newRecipe);

  const [dialog, setDialog] = useState<Dialog>(null);
  const [saveName, setSaveName] = useState("");
  const [selectedLoad, setSelectedLoad] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (dialog === "load") listRecipes();
  }, [dialog, listRecipes]);

  const handleSave = () => {
    const name = saveName.trim();
    if (!name) return;
    saveRecipe(name);
    setDialog(null);
    setSaveName("");
  };

  const handleLoad = () => {
    if (!selectedLoad) return;
    loadServerRecipe(selectedLoad);
    setDialog(null);
    setSelectedLoad(null);
  };

  const handleImport = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const ok = importRecipe(reader.result as string);
      if (!ok) alert("Invalid recipe JSON");
    };
    reader.readAsText(file);
    e.target.value = "";
  };

  const openSaveDialog = () => {
    setSaveName(recipeName || "");
    setDialog("save");
  };

  return (
    <>
      {recipeName && <span style={nameStyle}>{recipeName}</span>}

      <button style={btnStyle} onClick={newRecipe}>New</button>
      <button style={btnStyle} onClick={openSaveDialog}>Save</button>
      <button style={btnStyle} onClick={() => setDialog("load")}>Load</button>
      <button style={btnStyle} onClick={exportRecipe}>Export</button>
      <button style={btnStyle} onClick={() => fileInput.current?.click()}>Import</button>
      <input
        ref={fileInput}
        type="file"
        accept=".json"
        style={{ display: "none" }}
        onChange={handleImport}
      />

      {dialog === "save" && (
        <div style={overlayStyle} onClick={() => setDialog(null)}>
          <div style={dialogStyle} onClick={(e) => e.stopPropagation()}>
            <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--text-primary)" }}>
              Save Recipe
            </div>
            <input
              style={inputStyle}
              placeholder="Recipe name..."
              value={saveName}
              onChange={(e) => setSaveName(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleSave()}
              autoFocus
            />
            <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
              <button style={btnStyle} onClick={() => setDialog(null)}>Cancel</button>
              <button style={accentBtn} onClick={handleSave}>Save</button>
            </div>
          </div>
        </div>
      )}

      {dialog === "load" && (
        <div style={overlayStyle} onClick={() => setDialog(null)}>
          <div style={dialogStyle} onClick={(e) => e.stopPropagation()}>
            <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--text-primary)" }}>
              Load Recipe
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 4, overflow: "auto", maxHeight: 200 }}>
              {savedRecipes.length === 0 && (
                <div style={{ fontSize: "0.7rem", color: "var(--text-secondary)", padding: 8 }}>
                  No saved recipes
                </div>
              )}
              {savedRecipes.map((name) => (
                <div
                  key={name}
                  style={listItemStyle(selectedLoad === name)}
                  onClick={() => setSelectedLoad(name)}
                >
                  {name}
                </div>
              ))}
            </div>
            <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
              <button style={btnStyle} onClick={() => setDialog(null)}>Cancel</button>
              <button
                style={{ ...accentBtn, opacity: selectedLoad ? 1 : 0.4 }}
                onClick={handleLoad}
                disabled={!selectedLoad}
              >
                Load
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
