import { createOpenAIClient } from '@tanstack/openai-base'
import { BaseEmbeddingAdapter } from '@tanstack/ai/adapters'
import { toRunErrorPayload } from '@tanstack/ai/adapter-internals'
import { generateId } from '@tanstack/ai-utils'
import { requireTextOnlyEmbeddingInput } from '@tanstack/ai'
import {
  getVercelGatewayApiKeyFromEnv,
  withVercelGatewayDefaults,
} from '../utils/client'
import { mapGatewayModelOptions } from '../utils/map-gateway-options'
import type {
  EmbeddingOptions,
  EmbeddingResult,
  TokenUsage,
} from '@tanstack/ai'
import type OpenAI_SDK from 'openai'
import type { OpenAIClientLike } from '@tanstack/openai-base'
import type {
  VercelGatewayEmbeddingModel,
  VercelGatewayEmbeddingModelInputModalitiesByName,
  VercelGatewayEmbeddingModelProviderOptionsByName,
} from '../model-meta'
import type { VercelGatewayEmbeddingProviderOptions } from '../embedding/embedding-provider-options'
import type { VercelGatewayClientConfig } from '../utils/client'

export interface VercelGatewayEmbeddingConfig extends VercelGatewayClientConfig {
  /**
   * Default `modelOptions` for every call. The activity merges them under
   * the call's `modelOptions`. A key the call sets replaces the default key
   * in full.
   */
  defaultModelOptions?: VercelGatewayEmbeddingProviderOptions
}

/**
 * The Gateway embeddings endpoint takes at most 2048 inputs per request (the
 * same cap `@ai-sdk/gateway` declares as `maxEmbeddingsPerCall`), so larger
 * arrays are sent as several sequential requests.
 */
const VERCEL_GATEWAY_MAX_BATCH_SIZE = 2048

/**
 * Vercel AI Gateway embedding adapter.
 *
 * Talks to `POST /v1/embeddings` on the public OpenAI-compatible Gateway API.
 */
export class VercelGatewayEmbeddingAdapter<
  TModel extends VercelGatewayEmbeddingModel,
> extends BaseEmbeddingAdapter<
  TModel,
  VercelGatewayEmbeddingProviderOptions,
  VercelGatewayEmbeddingModelProviderOptionsByName,
  VercelGatewayEmbeddingModelInputModalitiesByName
> {
  readonly name = 'vercel-gateway' as const

  protected client: OpenAIClientLike

  constructor(
    { defaultModelOptions, ...config }: VercelGatewayEmbeddingConfig,
    model: TModel,
  ) {
    super(model, { defaultModelOptions })
    this.client = createOpenAIClient(withVercelGatewayDefaults(config))
  }

  async createEmbeddings(
    options: EmbeddingOptions<VercelGatewayEmbeddingProviderOptions>,
  ): Promise<EmbeddingResult> {
    const { model, logger } = options
    const texts = requireTextOnlyEmbeddingInput(options.input, this.name, model)
    const mapped = mapGatewayModelOptions(
      options.modelOptions as Record<string, unknown> | undefined,
    )

    try {
      const baseRequest = {
        ...mapped,
        model,
        encoding_format: 'float',
      } as const
      const dimensions =
        options.dimensions !== undefined
          ? { dimensions: options.dimensions }
          : {}
      const batchSize = VERCEL_GATEWAY_MAX_BATCH_SIZE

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

export function createVercelGatewayEmbedding<
  TModel extends VercelGatewayEmbeddingModel,
>(
  model: TModel,
  apiKey: string,
  config?: Omit<VercelGatewayEmbeddingConfig, 'apiKey'>,
): VercelGatewayEmbeddingAdapter<TModel> {
  return new VercelGatewayEmbeddingAdapter({ apiKey, ...config }, model)
}

export function vercelGatewayEmbedding<
  TModel extends VercelGatewayEmbeddingModel,
>(
  model: TModel,
  config?: Omit<VercelGatewayEmbeddingConfig, 'apiKey'>,
): VercelGatewayEmbeddingAdapter<TModel> {
  return createVercelGatewayEmbedding(
    model,
    getVercelGatewayApiKeyFromEnv(),
    config,
  )
}
