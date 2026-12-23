// Loaded explicitly with extension discovery disabled. Only the Python host has workspace access.
import { readFileSync } from "node:fs";

export default function (pi) {
  const read = (name) => JSON.parse(readFileSync(name, "utf8"));
  const { baseUrl, apiKey } = read("models.json").providers.databricks;
  for (const { name, description, parameters } of read("tools.json")) {
    pi.registerTool({
      name, label: name, description, parameters,
      async execute(_id, args, signal) {
        const response = await fetch(baseUrl + "/tool", {
          method: "POST",
          redirect: "error",
          signal,
          headers: { Authorization: "Bearer " + apiKey, "Content-Type": "application/json" },
          body: JSON.stringify({ name, args }),
        });
        if (!response.ok) throw new Error("Managed tool failed");
        return { content: [{ type: "text", text: await response.text() }], details: {} };
      },
    });
  }
}
