import { useEffect } from "react";
import { useWsStore } from "../stores/wsStore";
import { useParamStore } from "../stores/paramStore";
import { useAudioStore } from "../stores/audioStore";
import { useRecipeStore } from "../stores/recipeStore";
import type { ServerMessage } from "../types/messages";
import type { ParamDef } from "../types/params";

export function useWebSocket() {
  const connect = useWsStore((s) => s.connect);
  const setOnMessage = useWsStore((s) => s.setOnMessage);
  const connected = useWsStore((s) => s.connected);

  useEffect(() => {
    // Fetch param definitions
    fetch("/api/params")
      .then((r) => r.json())
      .then((defs: ParamDef[]) => {
        useParamStore.getState().setDefs(defs);
      })
      .catch(() => {});

    // Set up message handler
    const handler = (msg: ServerMessage) => {
      switch (msg.type) {
        case "param.snapshot":
          useParamStore.getState().loadSnapshot(msg.state);
          break;
        case "param.changed":
          useParamStore.getState().setParamLocal(msg.path, msg.value);
          break;
        case "render.started":
          useAudioStore.getState().onRenderStarted();
          break;
        case "render.complete":
          useAudioStore
            .getState()
            .onRenderComplete(msg.audio_url, msg.duration_sec, msg.peak_db);
          break;
        case "render.error":
          useAudioStore.getState().onRenderError(msg.error);
          break;
        case "recipe.render.started":
          useRecipeStore.getState().onRenderStarted(msg.scope);
          break;
        case "recipe.render.complete":
          useRecipeStore.getState().onRenderComplete();
          useAudioStore
            .getState()
            .onRenderComplete(msg.audio_url, msg.duration_sec, msg.peak_db);
          break;
        case "recipe.render.error":
          useRecipeStore.getState().onRenderError();
          useAudioStore.getState().onRenderError(msg.error);
          break;
        case "recipe.loaded": {
          const store = useRecipeStore.getState();
          store.loadRecipe(msg.recipe as never);
          if (msg.name) store.onRecipeSaved(msg.name);
          break;
        }
        case "recipe.saved":
          useRecipeStore.getState().onRecipeSaved((msg as { name: string }).name);
          break;
        case "recipe.list":
          useRecipeStore.getState().onRecipeList((msg as { recipes: string[] }).recipes);
          break;
      }
    };

    setOnMessage(handler);
    connect();
  }, [connect, setOnMessage]);

  return connected;
}
