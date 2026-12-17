#ifndef THREE_PHASES_QUERY_AGENT_HPP
#define THREE_PHASES_QUERY_AGENT_HPP

#include <algorithm>
#include <chrono>
#include <mpi_utils/mpi_alltoall.hpp>
#include <mpi_utils/serialize/Serializer.hpp>
#include "QueryAgent.hpp"

// Runs a batch in three phases, all ranks together: every query goes to the ranks its talk agent names (one
// exchange), the queries that came are answered (see QueryAgent::setParallelFor), and the answers go back
// (another exchange).
template<typename QueryData, typename AnswerType>
class ThreePhasesQueryAgent : public QueryAgent<QueryData, AnswerType>
{
public:
    ThreePhasesQueryAgent(const TalkAgent<QueryData> *talkAgent, AnswerAgent<QueryData, AnswerType> *answerAgent, bool sendToSelf = false, const MPI_Comm &comm = MPI_COMM_WORLD):
        QueryAgent<QueryData, AnswerType>(talkAgent, answerAgent, sendToSelf, comm)
    {};

    QueryBatchInfo<QueryData, AnswerType> runBatch(const std::vector<QueryData> &queries) override;

    inline std::vector<std::vector<size_t>> &getRecvData() override
    {
        return this->recvData;
    }

    inline std::vector<int> &getRecvProc() override
    {
        return this->recvProcessorsRanks;
    }

    inline void SetBatchTrace(QueryBatchTrace *Trace) override
    {
        this->BatchTrace = Trace;
    }

private:
    QueryBatchTrace *BatchTrace = nullptr;
    // The ranks that sent answers with values, in the order they first did (over the batches), and for each,
    // where the values it sent in the last batch are in that batch's result
    std::vector<int> recvProcessorsRanks;
    std::vector<std::vector<size_t>> recvData;
};

template<typename QueryData, typename AnswerType>
QueryBatchInfo<QueryData, AnswerType> ThreePhasesQueryAgent<QueryData, AnswerType>::runBatch(const std::vector<QueryData> &queries)
{
    using SubQuery = SubQueryData<QueryData>;
    using SubAnswer = SubQueryAnswer<AnswerType>;
    using TraceClock = std::chrono::steady_clock;
    const auto secondsSince = [](const auto &start) { return std::chrono::duration<double>(TraceClock::now() - start).count(); };

    QueryBatchTrace *const Trace = this->BatchTrace;
    if(Trace != nullptr)
    {
        *Trace = QueryBatchTrace();
    }

    QueryBatchInfo<QueryData, AnswerType> batch;
    batch.dataByRanks.resize(this->size);

    // 1. Every query to the ranks that may have values for it
    const auto submitStart = TraceClock::now();
    std::vector<std::vector<SubQuery>> toRanks(this->size);
    size_t subQueriesSent = 0;
    batch.queriesAnswers.reserve(queries.size());
    for(const QueryData &query : queries)
    {
        const size_t id = batch.queriesAnswers.size();
        batch.queriesAnswers.push_back({query, id, {}, {}});
        if(this->size == 1 and not this->sendToSelf)
        {
            continue;
        }
        for(const int &rank : this->talkAgent->getTalkList(query))
        {
            if(rank != this->rank or this->sendToSelf)
            {
                toRanks[rank].emplace_back(query, id);
                ++subQueriesSent;
            }
        }
    }
    auto start = TraceClock::now();
    std::vector<std::vector<SubQuery>> fromRanks = MPI_Exchange_all_to_all_sparse(toRanks, this->comm);
    const double sendExchangeSeconds = secondsSince(start);
    batch.communicatingSeconds += sendExchangeSeconds;
    if(Trace != nullptr)
    {
        Trace->SubmitSeconds += secondsSince(submitStart);
        Trace->SubQueriesSent = subQueriesSent;
    }

    // 2. The queries that came, by rank
    std::vector<std::pair<int, SubQuery>> received;
    for(int rank = 0; rank < this->size; ++rank)
    {
        for(SubQuery &subQuery : fromRanks[rank])
        {
            received.emplace_back(rank, std::move(subQuery));
        }
    }
    start = TraceClock::now();
    std::vector<std::vector<AnswerType>> values = this->answerInRankOrder(received);
    const double answerSeconds = secondsSince(start);
    batch.answeringSeconds += answerSeconds;
    if(Trace != nullptr)
    {
        Trace->ServeSeconds += answerSeconds;
        Trace->QueriesAnswered = received.size();
    }

    // 3. The answers back (omit 0-hit SubAnswers so empty queries send zero wire bytes and skip empty peers)
    std::vector<std::vector<SubAnswer>> answersToRanks(this->size);
    for(size_t q = 0; q < received.size(); ++q)
    {
        if(values[q].empty())
        {
            continue;
        }
        answersToRanks[received[q].first].emplace_back(received[q].second.parent_id, std::move(values[q]));
    }
    start = TraceClock::now();
    std::vector<std::vector<SubAnswer>> answersFromRanks = MPI_Exchange_all_to_all_sparse(answersToRanks, this->comm);
    const double answerExchangeSeconds = secondsSince(start);
    batch.communicatingSeconds += answerExchangeSeconds;
    if(Trace != nullptr)
    {
        Trace->DrainSeconds += answerExchangeSeconds;
    }

    // The values, by rank in the order of recvProcessorsRanks (a rank that sent values for the first time last)
    const auto rearrangeStart = TraceClock::now();
    size_t answersReceived = 0;
    for(int rank = 0; rank < this->size; ++rank)
    {
        answersReceived += answersFromRanks[rank].size();
        const bool sentValues = std::any_of(answersFromRanks[rank].begin(), answersFromRanks[rank].end(), [](const SubAnswer &answer) { return not answer.result.empty(); });
        if(sentValues and std::find(this->recvProcessorsRanks.begin(), this->recvProcessorsRanks.end(), rank) == this->recvProcessorsRanks.end())
        {
            this->recvProcessorsRanks.push_back(rank);
            this->recvData.emplace_back();
        }
    }
    for(size_t i = 0; i < this->recvProcessorsRanks.size(); ++i)
    {
        const int rank = this->recvProcessorsRanks[i];
        this->recvData[i].clear();
        for(SubAnswer &answer : answersFromRanks[rank])
        {
            QueryInfo<QueryData, AnswerType> &query = batch.queriesAnswers[answer.parent_id];
            for(AnswerType &value : answer.result)
            {
                query.resultIndices.push_back(batch.result.size());
                this->recvData[i].push_back(batch.result.size());
                query.finalResults.push_back(value);
                batch.dataByRanks[rank].push_back(value);
                batch.result.push_back(std::move(value));
            }
        }
    }
    if(Trace != nullptr)
    {
        Trace->RearrangeSeconds += secondsSince(rearrangeStart);
        Trace->AnswersReceived = answersReceived;
    }
    return batch;
}

#endif // THREE_PHASES_QUERY_AGENT_HPP
