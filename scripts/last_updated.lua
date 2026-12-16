-- Adds "Last updated YYYY-MM-DD" at the top of every HTML page.
-- Date: last commit that touched the page's source file. Model versions: the notebook's
-- metadata.latincy_models ({"la_core_web_sm": "3.9.8"}), written when its outputs are
-- re-executed; pages without it show the date alone.
local function trim(s) return (s:gsub("%s+$", "")) end

local function commit_date(path)
  local dir, name = pandoc.path.directory(path), pandoc.path.filename(path)
  local ok, out = pcall(pandoc.pipe, "git",
    { "-C", dir, "log", "-1", "--format=%cs", "--", name }, "")
  if ok and trim(out) ~= "" then return trim(out) end
end

local function models(path)
  if not path:match("%.ipynb$") then return {} end
  local f = io.open(path, "r")
  if not f then return {} end
  local ok, nb = pcall(quarto.json.decode, f:read("a"))
  f:close()
  local found = {}
  if ok and nb.metadata and nb.metadata.latincy_models then
    for name, version in pairs(nb.metadata.latincy_models) do
      table.insert(found, name .. " " .. version)
    end
    table.sort(found)
  end
  return found
end

function Pandoc(doc)
  if not quarto.doc.is_format("html") then return doc end
  local path = quarto.doc.input_file
  local date = commit_date(path)
  if not date then
    quarto.log.warning("last_updated: no commit date for " .. path)
    return doc
  end
  local inlines = pandoc.List({ pandoc.Str("Last updated " .. date) })
  for _, m in ipairs(models(path)) do
    inlines:insert(pandoc.Str(" · "))
    inlines:insert(pandoc.Code(m))
  end
  table.insert(doc.blocks, 1, pandoc.Div({ pandoc.Para(inlines) },
    pandoc.Attr("", { "last-updated", "text-muted", "small" })))
  return doc
end
