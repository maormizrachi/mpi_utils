#ifndef QUERY_DATA_HPP
#define QUERY_DATA_HPP

#include <chrono>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <mpi_utils/serialize/Serializer.hpp>

template<typename QueryData>
struct SubQueryData
                    : public Serializable
{
    size_t parent_id;
    QueryData data;

    SubQueryData(const QueryData &data, size_t parent_id): data(data), parent_id(parent_id)
    {};

    virtual ~SubQueryData() = default;

    SubQueryData(): data(QueryData()), parent_id(0){};

        virtual size_t load(const Serializer *serializer, size_t byteOffset) override
        {
            size_t bytes = 0;
            bytes += serializer->extract(this->parent_id, byteOffset);
            bytes += this->data.load(serializer, byteOffset + bytes);
            return bytes;
        }

        virtual size_t dump(Serializer *serializer) const override
        {
            size_t bytes = 0;
            bytes += serializer->insert(this->parent_id);
            bytes += this->data.dump(serializer);
            return bytes;
        }
};

// The answer to a sub-query: its query's id, and the values found
template<typename AnswerType>
struct SubQueryAnswer : public Serializable
{
    size_t parent_id;
    std::vector<AnswerType> result;

    SubQueryAnswer(size_t parent_id = std::numeric_limits<size_t>::max(), std::vector<AnswerType> result = std::vector<AnswerType>()) : parent_id(parent_id), result(std::move(result))
    {}

    virtual size_t load(const Serializer *serializer, size_t byteOffset) override
    {
        size_t bytes = 0;
        bytes += serializer->extract(this->parent_id, byteOffset);
        bytes += serializer->extract(this->result, byteOffset + bytes);
        return bytes;
    }

    virtual size_t dump(Serializer *serializer) const override
    {
        size_t bytes = 0;
        bytes += serializer->insert(this->parent_id);
        bytes += serializer->insert(this->result);
        return bytes;
    }
};

template<typename QueryData, typename AnswerType>
struct QueryInfo
{
    QueryData data;
    size_t id;
    // int subQueriesNum;
    std::vector<AnswerType> finalResults;
    // where each of finalResults is in the batch's result (filled by BuffersManagerQueryAgent and ThreePhasesQueryAgent)
    std::vector<size_t> resultIndices;
};

template<typename QueryData, typename AnswerType>
struct QueryBatchInfo
{
    std::vector<QueryInfo<QueryData, AnswerType>> queriesAnswers;
    std::vector<AnswerType> result;
    std::vector<std::vector<AnswerType>> dataByRanks;
    #ifdef TIMING
        std::chrono::system_clock::time_point beginClockTime;
        double finishSubmittingTime = 0;
        double receivedAllTime = 0;
        double finishTime = 0;
    #endif // TIMING
    // Wall time answering other ranks' queries, and in the batch's closing barrier (BuffersManagerQueryAgent)
    // or its exchanges (ThreePhasesQueryAgent)
    double answeringSeconds = 0;
    double communicatingSeconds = 0;
};

#endif // QUERY_DATA_HPP
