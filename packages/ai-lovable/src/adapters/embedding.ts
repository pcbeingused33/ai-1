import { createOpenAIClient } from '@tanstack/openai-base'
import { BaseEmbeddingAdapter } from '@tanstack/ai/adapters'
import { toRunErrorPayload } from '@tanstack/ai/adapter-internals'
import { generateId } from '@tanstack/ai-utils'
import { requireTextOnlyEmbeddingInput } from '@tanstack/ai'
import { getLovableApiKeyFromEnv, withLovableDefaults } from '../utils/client'
import type {
  EmbeddingOptions,
  EmbeddingResult,
  TokenUsage,
} from '@tanstack/ai'
import type OpenAI_SDK from 'openai'
import type { OpenAIClientLike } from '@tanstack/openai-base'
import type {
  LovableEmbeddingModel,
  LovableEmbeddingModelInputModalitiesByName,
  LovableEmbeddingModelProviderOptionsByName,
} from '../model-meta'
import type { LovableEmbeddingProviderOptions } from '../embedding/embedding-provider-options'
import type { LovableClientConfig } from '../utils/client'

export interface LovableEmbeddingConfig extends LovableClientConfig {
  /**
   * Default `modelOptions` for every call. The activity merges them under
   * the call's `modelOptions`. A key the call sets replaces the default key
   * in full.
   */
  defaultModelOptions?: LovableEmbeddingProviderOptions
}

/**
 * Inputs per request for each upstream provider: Gemini's batch endpoint takes
 * at most 100 inputs and OpenAI's embeddings endpoint at most 2048, so larger
 * arrays are sent as several sequential requests.
 */
function lovableMaxBatchSize(model: string): number {
  return model.startsWith('google/') ? 100 : 2048
}

export class LovableEmbeddingAdapter<
  TModel extends LovableEmbeddingModel,
> extends BaseEmbeddingAdapter<
  TModel,
  LovableEmbeddingProviderOptions,
  LovableEmbeddingModelProviderOptionsByName,
  LovableEmbeddingModelInputModalitiesByName
> {
  readonly name = 'lovable' as const

  protected client: OpenAIClientLike

  constructor(
    { defaultModelOptions, ...config }: LovableEmbeddingConfig,
    model: TModel,
  ) {
    super(model, { defaultModelOptions })
    this.client = createOpenAIClient(withLovableDefaults(config))
  }

  async createEmbeddings(
    options: EmbeddingOptions<LovableEmbeddingProviderOptions>,
  ): Promise<EmbeddingResult> {
    const { model, logger, modelOptions } = options
    const texts = requireTextOnlyEmbeddingInput(options.input, this.name, model)

    try {
      const baseRequest = {
        ...modelOptions,
        model,
        encoding_format: 'float',
      } as const
      const dimensions =
        options.dimensions !== undefined
          ? { dimensions: options.dimensions }
          : {}
      const batchSize = lovableMaxBatchSize(model)

      logger.request(
        `activity=embed provider=${this.name} model=${model} inputs=${texts.length}`,
        { provider: this.name, model },
      )

      const embeddings: EmbeddingResult['embeddings'] = []
      let promptTokens = 0
      let totalTokens = 0

      for (let start = 0; start < texts.length; start += batchSize) {
        const request: OpenAI_SDK.EmbeddingCreateParams = {
          ...baseRequest,
          ...dimensions,
          input: texts.slice(start, start + batchSize),
        }

        const response = options.abortSignal
          ? await this.client.embeddings.create(request, {
              signal: options.abortSignal,
            })
          : await this.client.embeddings.create(request)

        for (const item of response.data) {
          embeddings.push({ vector: item.embedding, index: start + item.index })
        }
        promptTokens += response.usage.prompt_tokens
        totalTokens += response.usage.total_tokens
      }

      const usage: TokenUsage = {
        promptTokens,
        completionTokens: 0,
        totalTokens,
      }

      return {
        id: generateId(this.name),
        model,
        embeddings,
        usage,
      }
    } catch (error: unknown) {
      logger.errors(`${this.name}.createEmbeddings fatal`, {
        error: toRunErrorPayload(error, `${this.name}.createEmbeddings failed`),
        source: `${this.name}.createEmbeddings`,
      })
      throw error
    }
  }
}

export function createLovableEmbedding<TModel extends LovableEmbeddingModel>(
  model: TModel,
  apiKey: string,
  config?: Omit<LovableEmbeddingConfig, 'apiKey'>,
): LovableEmbeddingAdapter<TModel> {
  return new LovableEmbeddingAdapter({ apiKey, ...config }, model)
}

export function lovableEmbedding<TModel extends LovableEmbeddingModel>(
  model: TModel,
  config?: Omit<LovableEmbeddingConfig, 'apiKey'>,
): LovableEmbeddingAdapter<TModel> {
  return createLovableEmbedding(model, getLovableApiKeyFromEnv(), config)
}
