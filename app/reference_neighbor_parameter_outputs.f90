program reference_neighbor_parameter_outputs
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
    radius_neighbors_regressor,neighbor_probability
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use sklearn_neighbors,only:neighbor_metric_parameters
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(csr_matrix)::sx,sq
  type(neighbor_metric_parameters)::configured
  character(32)::parameter_case
  type(kneighbors_classifier)::kc,kc_empty
  type(kneighbors_regressor)::kr,kr_empty
  type(radius_neighbors_classifier)::rc,rc_empty
  type(radius_neighbors_regressor)::rr,rr_empty
  type(neighbor_probability),allocatable::prob(:)
  real(dp),allocatable::x(:,:),q(:,:),yr(:,:),truth_r(:,:),prediction(:,:),vector(:),flat(:),classes(:)
  integer,allocatable::yc(:,:),truth_c(:,:),labels(:,:),single(:)
  real(dp)::radius,score,power,remaining_p
  integer::model,n,p,t,m,implicit_query,k,score_flag,i,j,status,at,total,storage,query_storage
  character(16)::metric,weights
  do
    read(*,*,iostat=status)model,n,p,t,m,implicit_query,k,radius,metric,weights,score_flag,power,parameter_case,storage,query_storage
    if(status/=0)exit
    allocate(x(n,p),q(m,p),yr(n,t),yc(n,t),truth_r(max(n,m),t),truth_c(max(n,m),t))
    do i=1,n;read(*,*)x(i,:);end do
    do i=1,m;read(*,*)q(i,:);end do
    do j=1,t
      do i=1,n
        yr(i,j)=sin(real(i+2*j,dp))+.1_dp*i
        yc(i,j)=6*mod(i+j,3)-4
        if(t>1)yc(i,j)=mod(i+j,2)
      end do
      do i=1,max(n,m)
        truth_r(i,j)=.2_dp*i-.1_dp*j
        truth_c(i,j)=6*mod(i+j,3)-4
        if(t>1)truth_c(i,j)=mod(i+j,2)
      end do
    end do
    kc=kc_empty;kr=kr_empty;rc=rc_empty;rr=rr_empty
    kc%algorithm='brute';kr%algorithm='brute';rc%algorithm='brute';rr%algorithm='brute'
    sx=csr_from_dense(x);sq=csr_from_dense(q)
    configured=parameter_values(parameter_case,p)
    score=ieee_value(0._dp,ieee_quiet_nan)
    select case(model)
    case(0)
      kc%metric_params=configured
      kc%p=power
      kc%metric=metric;kc%weights=weights
      kc%n_neighbors=k
      if(t==1)then
        if(storage==0)then
        call kc%fit(x,yc(:,1))
        else
        call kc%fit(sx,yc(:,1))
        end if
      else
        if(storage==0)then
        call kc%fit(x,yc)
        else
        call kc%fit(sx,yc)
        end if
      end if
      if(implicit_query/=0)then
        labels=kc%predict_matrix_mutable()
        prediction=real(labels,dp);prob=kc%predict_proba_multioutput_mutable()
        if(t==1)then
          single=kc%predict_mutable()
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kc%score_mutable(y=truth_c(:n,1))
          else
            score=kc%score_mutable(y=truth_c(:n,:))
          end if
        end if
      else
        if(query_storage==0)then
        labels=kc%predict_matrix_mutable(q)
        prediction=real(labels,dp);prob=kc%predict_proba_multioutput_mutable(q)
        if(t==1)then
          single=kc%predict_mutable(q)
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kc%score_mutable(q,y=truth_c(:m,1))
          else
            score=kc%score_mutable(q,y=truth_c(:m,:))
          end if
        end if
        else
        labels=kc%predict_matrix_mutable(sq)
        prediction=real(labels,dp);prob=kc%predict_proba_multioutput_mutable(sq)
        if(t==1)then
          single=kc%predict_mutable(sq)
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kc%score_mutable(sq,y=truth_c(:m,1))
          else
            score=kc%score_mutable(sq,y=truth_c(:m,:))
          end if
        end if
        end if
      end if
      total=0
      do j=1,size(prob);total=total+size(prob(j)%values);end do
      flat=[real(dp)::];classes=[real(dp)::]
      do j=1,size(prob)
        flat=[flat,reshape(transpose(prob(j)%values),[size(prob(j)%values)])]
        classes=[classes,real(prob(j)%classes,dp)]
      end do
    case(1)
      kr%metric_params=configured
      kr%p=power
      kr%metric=metric;kr%weights=weights
      kr%n_neighbors=k
      if(t==1)then
        if(storage==0)then
        call kr%fit(x,yr(:,1))
        else
        call kr%fit(sx,yr(:,1))
        end if
      else
        if(storage==0)then
        call kr%fit(x,yr)
        else
        call kr%fit(sx,yr)
        end if
      end if
      if(implicit_query/=0)then
        prediction=kr%predict_matrix()
        if(t==1)then
          vector=kr%predict()
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kr%score(y=truth_r(:n,1))
          else
            score=kr%score(y=truth_r(:n,:))
          end if
        end if
      else
        if(query_storage==0)then
        prediction=kr%predict_matrix(q)
        if(t==1)then
          vector=kr%predict(q)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kr%score(q,y=truth_r(:m,1))
          else
            score=kr%score(q,y=truth_r(:m,:))
          end if
        end if
        else
        prediction=kr%predict_matrix(sq)
        if(t==1)then
          vector=kr%predict(sq)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kr%score(sq,y=truth_r(:m,1))
          else
            score=kr%score(sq,y=truth_r(:m,:))
          end if
        end if
        end if
      end if
      flat=[real(dp)::];classes=[real(dp)::]
    case(2)
      rc%metric_params=configured
      rc%p=power
      rc%metric=metric;rc%weights=weights
      rc%radius=radius
      rc%outlier_mode='most_frequent'
      if(t==1)then
        if(storage==0)then
        call rc%fit(x,yc(:,1))
        else
        call rc%fit(sx,yc(:,1))
        end if
      else
        if(storage==0)then
        call rc%fit(x,yc)
        else
        call rc%fit(sx,yc)
        end if
      end if
      if(implicit_query/=0)then
        labels=rc%predict_matrix_mutable()
        prediction=real(labels,dp);prob=rc%predict_proba_multioutput_mutable()
        if(t==1)then
          single=rc%predict_mutable()
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rc%score_mutable(y=truth_c(:n,1))
          else
            score=rc%score_mutable(y=truth_c(:n,:))
          end if
        end if
      else
        if(query_storage==0)then
        labels=rc%predict_matrix_mutable(q)
        prediction=real(labels,dp);prob=rc%predict_proba_multioutput_mutable(q)
        if(t==1)then
          single=rc%predict_mutable(q)
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rc%score_mutable(q,y=truth_c(:m,1))
          else
            score=rc%score_mutable(q,y=truth_c(:m,:))
          end if
        end if
        else
        labels=rc%predict_matrix_mutable(sq)
        prediction=real(labels,dp);prob=rc%predict_proba_multioutput_mutable(sq)
        if(t==1)then
          single=rc%predict_mutable(sq)
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rc%score_mutable(sq,y=truth_c(:m,1))
          else
            score=rc%score_mutable(sq,y=truth_c(:m,:))
          end if
        end if
        end if
      end if
      total=0
      do j=1,size(prob);total=total+size(prob(j)%values);end do
      flat=[real(dp)::];classes=[real(dp)::]
      do j=1,size(prob)
        flat=[flat,reshape(transpose(prob(j)%values),[size(prob(j)%values)])]
        classes=[classes,real(prob(j)%classes,dp)]
      end do
    case(3)
      rr%metric_params=configured
      rr%p=power
      rr%metric=metric;rr%weights=weights
      rr%radius=radius
      if(t==1)then
        if(storage==0)then
        call rr%fit(x,yr(:,1))
        else
        call rr%fit(sx,yr(:,1))
        end if
      else
        if(storage==0)then
        call rr%fit(x,yr)
        else
        call rr%fit(sx,yr)
        end if
      end if
      if(implicit_query/=0)then
        prediction=rr%predict_matrix()
        if(t==1)then
          vector=rr%predict()
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rr%score(y=truth_r(:n,1))
          else
            score=rr%score(y=truth_r(:n,:))
          end if
        end if
      else
        if(query_storage==0)then
        prediction=rr%predict_matrix(q)
        if(t==1)then
          vector=rr%predict(q)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rr%score(q,y=truth_r(:m,1))
          else
            score=rr%score(q,y=truth_r(:m,:))
          end if
        end if
        else
        prediction=rr%predict_matrix(sq)
        if(t==1)then
          vector=rr%predict(sq)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rr%score(sq,y=truth_r(:m,1))
          else
            score=rr%score(sq,y=truth_r(:m,:))
          end if
        end if
        end if
      end if
      flat=[real(dp)::];classes=[real(dp)::]
    end select
    remaining_p=ieee_value(0._dp,ieee_quiet_nan)
    select case(model)
    case(0);if(allocated(kc%metric_params%p))remaining_p=kc%metric_params%p
    case(1);if(allocated(kr%metric_params%p))remaining_p=kr%metric_params%p
    case(2);if(allocated(rc%metric_params%p))remaining_p=rc%metric_params%p
    case(3);if(allocated(rr%metric_params%p))remaining_p=rr%metric_params%p
    end select
    write(*,'(*(i0,1x))')shape(prediction)
    write(*,'(*(es26.17e3,1x))')transpose(prediction)
    write(*,'(*(es26.17e3,1x))')vector
    write(*,'(*(es26.17e3,1x))')classes
    write(*,'(*(es26.17e3,1x))')flat
    write(*,'(*(es26.17e3,1x))')score
    write(*,'(*(es26.17e3,1x))')remaining_p
    deallocate(x,q,yr,yc,truth_r,truth_c)
  end do
contains

  function parameter_values(which,features)result(value)
    character(*),intent(in)::which
    integer,intent(in)::features
    type(neighbor_metric_parameters)::value
    real(dp)::variance(features),precision(features,features),weights(features)
    integer::j
    variance=[(1._dp+.25_dp*j,j=1,features)];weights=[(.25_dp+.5_dp*j,j=1,features)]
    precision=0
    do j=1,features;precision(j,j)=1/variance(j);end do
    if(features>1)then
      precision(1,2)=.05_dp;precision(2,1)=.05_dp
    end if
    select case(which)
    case('none')
    case('weights');value%w=weights
    case('weighted');value%p=3;value%w=weights
    case('weighted_half');value%p=.5_dp;value%w=weights
    case('p1');value%p=1
    case('p2');value%p=2
    case('p3');value%p=3
    case('p_half');value%p=.5_dp
    case('p_zero');value%p=0
    case('p_nan');value%p=ieee_value(0._dp,ieee_quiet_nan)
    case('variance');value%v=variance
    case('variance_wrong');value%v=[variance,1._dp]
    case('variance_zero');value%v=spread(0._dp,1,features)
    case('precision');value%vi=precision
    case('precision_wrong');allocate(value%vi(features+1,features+1));value%vi=1
    case('covariance');allocate(value%covariance(features,features));value%covariance=0
      do j=1,features;value%covariance(j,j)=variance(j);end do
    case('covariance_precision');value%vi=precision
      allocate(value%covariance(features,features));value%covariance=0
      do j=1,features;value%covariance(j,j)=variance(j);end do
    case default;call require(.false.,'unknown parameter fixture')
    end select
  end function
end program
