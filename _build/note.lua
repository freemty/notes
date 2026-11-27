-- Pandoc filter for Yuanbo's Notes: cover page, callout boxes, centered images,
-- and formulas kept with their introducing paragraph. LaTeX output only.

local is_latex = FORMAT:match('latex') ~= nil
local has_cover = false
local boxes = { mine = 'NoteMine', check = 'NoteCheck', key = 'NoteKey' }

local function latex(text) return pandoc.RawBlock('latex', text) end

function Header(block)
  if not is_latex or block.level ~= 1 or has_cover then return nil end
  has_cover = true
  local title = pandoc.write(pandoc.Pandoc({ pandoc.Plain(block.content) }), 'latex')
  local short = pandoc.utils.stringify(block.content):gsub('[：:].*$', '')
  return {
    latex('\\renewcommand{\\NoteShortTitle}{' .. short .. '}'),
    latex('\\NoteCover{' .. title .. '}'),
  }
end

function Div(block)
  if not is_latex then return nil end
  if block.classes:includes('anim') then
    local inner = pandoc.utils.stringify(block.content)
    return pandoc.Para({ pandoc.Emph({ pandoc.Str('【网页版此处有动画】' .. inner) }) })
  end
  for class, env in pairs(boxes) do
    if block.classes:includes(class) then
      local out = pandoc.List({ latex('\\begin{' .. env .. '}') })
      out:extend(block.content)
      out:insert(latex('\\end{' .. env .. '}'))
      return out
    end
  end
end

function Para(block)
  if is_latex and #block.content == 1 and block.content[1].t == 'Image' then
    return { latex('\\begin{center}'), pandoc.Plain(block.content), latex('\\end{center}') }
  end
end

function Blocks(blocks)
  if not is_latex then return nil end
  local result = pandoc.List()
  for _, block in ipairs(blocks) do
    local display = block.t == 'Para' and #block.content == 1
      and block.content[1].t == 'Math' and block.content[1].mathtype == 'DisplayMath'
    local previous = result[#result]
    if display and previous and previous.t == 'Para' then
      result:remove(#result)
      result:extend({ latex('\\begin{NoteFormula}'), previous, block, latex('\\end{NoteFormula}') })
    else
      result:insert(block)
    end
  end
  return result
end
