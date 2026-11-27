-- Pandoc filter for the web edition: lift the single H1 into the page title (the template renders it in the hero),
-- and keep animation placeholders as empty mount points.
local title = nil

function Header(el)
  if el.level == 1 and not title then
    title = pandoc.utils.stringify(el.content)
    return {}
  end
end

function Div(el)
  if el.classes:includes('anim') then
    el.content = { pandoc.Para({ pandoc.Emph({ pandoc.Str('动画加载中……') }) }) }
    return el
  end
end

function Meta(meta)
  if title and not meta.pagetitle then meta.pagetitle = title end
  if title and not meta.shorttitle then
    local short = title:gsub('：.*$', ''):gsub(':.*$', '')
    meta.shorttitle = short .. ' 笔记'
  end
  return meta
end

return { { Header = Header, Div = Div }, { Meta = Meta } }
