program test_neighbor_gram
 use sklearn_common,only:dp,require
 use sklearn_neighbor_gram,only:neighbor_row_norm,neighbor_middle_term
 use sklearn_neighbor_functions,only:kneighbors_graph
 use sklearn_sparse,only:csr_matrix
 implicit none
 real(dp)::u(16),x(1,16),norm,middle,a(17),b(17)
 type(csr_matrix)::graph
 ! Actual scipy OpenBLAS 0.3.28 through sklearn's _dot/_gemm wrappers.
 u=[-.8795760690874841_dp,-.2432477723209184_dp,.6740307397120452_dp,.3449463205997444_dp, &
  -.6252848420573858_dp,-.20645163259513075_dp,-.8715974190766754_dp,-.870105814372861_dp, &
  .39814763825715854_dp,-.6652552234417677_dp,.1336772436581866_dp,.786214675313658_dp, &
  -.0053172121614025025_dp,-.5465660754572188_dp,.5545796309718483_dp,.46951714473235734_dp]
 norm=neighbor_row_norm(u);middle=neighbor_middle_term(u,u,1,1,1,1)
 call require(norm==5.420355380866347_dp,'Source neighbor BLAS norm')
 call require(middle==-10.840710761732693_dp,'Source neighbor BLAS middle term')
 call require(norm/=-middle/2,'distinct norm and GEMM accumulation retained')
 x(1,:)=u;graph=kneighbors_graph(x,1,mode='distance',include_self=.true.)
 call require(abs(graph%data(1)-4.2146848510894035e-8_dp)<1.e-22_dp,'Source nonzero diagonal rounding')
 a=[ &
  1000000.8225449121_dp, 999998.77915635007_dp, 1000000.208863595_dp, &
  999998.04032987612_dp, 999998.67181395111_dp, 1000000.1968612359_dp, &
  1000000.73846658_dp, 1000000.1713682812_dp, 999999.88435171766_dp, &
  999999.69889630436_dp, 999998.52147800964_dp, 999999.28015579155_dp, &
  999999.53936122905_dp, 1000001.0571222262_dp, 1000000.3436182896_dp, &
  999998.23695984459_dp, 1000000.3240839693_dp]
 b=[ &
  999999.61491771962_dp, 999999.32307799964_dp, 1000000.6116762889_dp, &
  1000001.0309995225_dp, 1000000.9312801191_dp, 999999.16078247677_dp, &
  999999.6907876241_dp, 1000000.3312634313_dp, 1000000.9755451272_dp, &
  999999.52082576219_dp, 999999.81434102333_dp, 999998.89366502594_dp, &
  999998.80379337596_dp, 1000000.8125258224_dp, 1000001.3562400285_dp, &
  999999.92798987846_dp, 1000001.0035328979_dp]
 call require(neighbor_middle_term(a,b,12,245,1,241)==-33999992637353.527_dp,'Source two-lane generic tail')
 call require(neighbor_middle_term(a,b,12,245,1,245)==-33999992637353.527_dp,'Source four-lane generic tail')
 print *,'Neighbor norm, GEMM accumulation and diagonal rounding passed'
end program
