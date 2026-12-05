import { useEffect, useState } from "react";

// state that survives a page refresh (this browser tab only); storage failures fall back to plain state
export function useStored(key, initial) {
  const [value, setValue] = useState(() => {
    try {
      const raw = sessionStorage.getItem("app1." + key);
      return raw === null ? initial : JSON.parse(raw);
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    try {
      sessionStorage.setItem("app1." + key, JSON.stringify(value));
    } catch {
      /* storage full or blocked: keep working without it */
    }
  }, [key, value]);
  return [value, setValue];
}
