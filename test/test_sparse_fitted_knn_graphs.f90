program test_sparse_fitted_knn_graphs
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_neighbors,only:nearest_neighbors,kneighbors_classifier,kneighbors_regressor,kneighbors_graph
  implicit none
  type(nearest_neighbors)::nn
  type(kneighbors_classifier)::classifier
  type(kneighbors_regressor)::regressor
  type(csr_matrix)::x,g
  integer::ptr(14),columns(91),wanted(13,3),kind,c,i,k
  real(dp)::values(91)
  ptr=[ &
    1,8,15,22, &
    29,36,43,50, &
    57,64,71,78, &
    85,92]
  columns=[ &
    3,3,2,2, &
    1,1,1,3, &
    3,2,2,1, &
    1,1,3,3, &
    2,2,1,1, &
    1,3,3,2, &
    2,1,1,1, &
    3,3,2,2, &
    1,1,1,3, &
    3,2,2,1, &
    1,1,3,3, &
    2,2,1,1, &
    1,3,3,2, &
    2,1,1,1, &
    3,3,2,2, &
    1,1,1,3, &
    3,2,2,1, &
    1,1,3,3, &
    2,2,1,1, &
    1,3,3,2, &
    2,1,1,1, &
    3,3,2,2, &
    1,1,1]
  values=[ &
    -0.068534463840554394_dp,-0.20560339152166318_dp,0.074686384377117471_dp,0.22405915313135241_dp, &
    0.0_dp,0.0_dp,0.0_dp,-0.24791163874911559_dp, &
    -0.74373491624734678_dp,-0.11366769629293064_dp,-0.34100308887879194_dp,-0.22264795968931855_dp, &
    -0.66794387906795571_dp,0.0_dp,-0.12305162963783241_dp,-0.36915488891349724_dp, &
    0.33505381138863338_dp,1.0051614341659001_dp,0.0_dp,0.0_dp, &
    0.0_dp,0.089221752040015187_dp,0.26766525612004555_dp,0.0_dp, &
    0.0_dp,-0.1551187249549851_dp,-0.46535617486495529_dp,0.0_dp, &
    -0.068534463840554394_dp,-0.20560339152166318_dp,0.074686384377117471_dp,0.22405915313135241_dp, &
    0.0_dp,0.0_dp,0.0_dp,0.0_dp, &
    0.0_dp,-0.33605363682127048_dp,-1.0081609104638114_dp,0.0_dp, &
    0.0_dp,0.0_dp,-0.46043375944793308_dp,-1.3813012783437992_dp, &
    -0.32238443494624403_dp,-0.96715330483873208_dp,-0.47530568495021103_dp,-1.425917054850633_dp, &
    0.0_dp,0.0_dp,0.0_dp,-0.3168616203609258_dp, &
    -0.9505848610827774_dp,-0.058772782768670317_dp,-0.17631834830601095_dp,0.0_dp, &
    -0.62918992770512827_dp,-1.8875697831153848_dp,0.0_dp,0.0_dp, &
    0.039187771656056289_dp,0.11756331496816887_dp,0.0_dp,0.0_dp, &
    0.0_dp,-0.012125236350267996_dp,-0.036375709050803992_dp,0.0_dp, &
    0.0_dp,0.0_dp,-0.24462976951415988_dp,-0.73388930854247958_dp, &
    0.0_dp,0.0_dp,-0.38253394137634839_dp,-1.1476018241290451_dp, &
    0.0_dp,-0.20188366883297412_dp,-0.60565100649892234_dp,0.0_dp, &
    0.0_dp,-0.20220930985639982_dp,-0.60662792956919942_dp,0.0_dp, &
    0.0_dp,0.0_dp,0.0_dp,0.0_dp, &
    0.0_dp,0.0_dp,0.0_dp]
  wanted(:,1)=[ &
    7,11,9,12, &
    8,10,6,5, &
    1,4,13,3, &
    0]
  wanted(:,2)=[ &
    2,7,11,9, &
    12,8,10,6, &
    5,1,4,13, &
    0]
  wanted(:,3)=[ &
    2,7,11,9, &
    12,8,10,6, &
    5,1,4,13, &
    3]
  x=csr_from_arrays(13,3,ptr,columns,values)
  nn%metric='cosine';nn%algorithm='brute';call nn%fit(x)
  classifier%metric='cosine';call classifier%fit(x,[(mod(i,2),i=1,13)])
  regressor%metric='cosine';call regressor%fit(x,[(real(i,dp),i=1,13)])
  do c=1,3
    k=12;if(c==3)k=13
    do kind=1,3
      select case(kind)
      case(1);g=kneighbors_graph(nn,k,mode='distance',metric='cosine',include_self=c/=1)
      case(2);g=kneighbors_graph(classifier,k,mode='distance',metric='cosine',include_self=c/=1)
      case(3);g=kneighbors_graph(regressor,k,mode='distance',metric='cosine',include_self=c/=1)
      end select
      call require(all(g%indices(g%indptr(2):g%indptr(3)-1)==wanted(:k,c)), &
        'raw CSR fitted cosine graph preserves Source neighbor ordering')
      call require(all(x%indptr==ptr).and.all(x%indices==columns).and.all(x%data==values), &
        'fitted functional graph preserves caller CSR storage')
    end do
  end do
  print *,'Raw CSR fitted KNN cosine graph ordering and caller ownership passed'
end program
