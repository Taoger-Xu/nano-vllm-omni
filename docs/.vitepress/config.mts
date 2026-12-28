import { defineConfig } from 'vitepress'

const modelGuides = [
  {
    text: 'Category 1 · Qwen2.5-Omni-3B',
    items: [
      { text: '通用框架能力', link: '/Qwen2.5-Omni-3B' },
      { text: 'Qwen2.5-Omni-3B 接入实战', link: '/Qwen2.5-Omni-3B-practice' },
    ],
  },
  {
    text: 'Category 5 · LingBot-World 2.0',
    items: [
      { text: '模型架构', link: '/LingBot-World-model' },
      { text: '推理框架设计', link: '/LingBot-World' },
      { text: '接入实战', link: '/LingBot-World-practice' },
      { text: '高级特性', link: '/LingBot-World-advanced' },
    ],
  },
  {
    text: 'Category 5 · Vidu-S3',
    items: [
      { text: '模型架构', link: '/Vidu-S3/model' },
    ],
  },
]

export default defineConfig({
  base: '/nano-vllm-omni/',
  lang: 'zh-CN',
  title: 'nano-vllm-omni',
  description: '极简、可读、Agent-Native 的全模态推理引擎教程与文档（对标 vLLM-Omni）',

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/nano-vllm-omni/mark.svg' }],
  ],

  markdown: {
    math: true,
    config(md) {
      const fence = md.renderer.rules.fence!
      md.renderer.rules.fence = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        if (token.info.trim() === 'mermaid') {
          return '<MermaidDiagram source="' + encodeURIComponent(token.content) + '" />\n'
        }
        return fence(tokens, idx, options, env, self)
      }
    },
    lineNumbers: true,
  },

  lastUpdated: true,

  themeConfig: {
    logo: '/mark.svg',
    siteTitle: 'nano-vllm-omni',

    nav: [
      { text: '首页', link: '/' },
      { text: '模型全景 & Agent-Native', link: '/model_landscape_and_agent_native' },
      { text: 'User Interface', link: '/architecture' },
      { text: '模型实战', items: modelGuides },
      { text: '路线图', link: '/roadmap' },
    ],

    sidebar: [
      {
        text: '一、全景与核心抽象',
        collapsed: false,
        items: [
          { text: '六类模型全景 & Agent-Native', link: '/model_landscape_and_agent_native' },
          { text: '一套 Stage 抽象如何支持六类模型', link: '/review' },
          { text: 'User Interface · 用户接口', link: '/architecture' },
          { text: '核心接口契约（Interfaces）', link: '/interfaces' },
        ],
      },
      {
        text: '二、模型接入实战',
        collapsed: false,
        items: modelGuides.map(group => ({ ...group, collapsed: false })),
      },
      {
        text: '三、开发与规划',
        collapsed: false,
        items: [
          { text: '文档开发规范', link: '/documentation-guide' },
          { text: '项目路线图（Roadmap）', link: '/roadmap' },
        ],
      },
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/Taoger-Xu/nano-vllm-omni' },
    ],

    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '未找到相关内容',
            resetButtonTitle: '清除搜索条件',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' },
          },
        },
      },
    },

    outline: {
      level: [2, 3],
      label: '本页目录',
    },

    docFooter: {
      prev: '上一篇',
      next: '下一篇',
    },

    lastUpdated: {
      text: '最后更新于',
    },

    footer: {
      message: '基于 MIT / Apache-2.0 开源学习项目构建 · 灵感源自 vLLM-Omni、nano-vllm 与 PithTrain',
      copyright: 'Copyright © 2026 nano-vllm-omni',
    },
  },
})
