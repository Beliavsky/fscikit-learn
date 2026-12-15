program reference_neighbor_object_outputs
  use sklearn_common,only:dp
  use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
    radius_neighbors_regressor,neighbor_probability
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use sklearn_distance_metrics,only:distance_metric,get_metric
  implicit none
  type(distance_metric)::configured
  type(kneighbors_classifier)::kc,kc_empty
  type(kneighbors_regressor)::kr,kr_empty
  type(radius_neighbors_classifier)::rc,rc_empty
  type(radius_neighbors_regressor)::rr,rr_empty
  type(neighbor_probability),allocatable::prob(:)
  real(dp),allocatable::x(:,:),q(:,:),yr(:,:),truth_r(:,:),prediction(:,:),vector(:),flat(:),classes(:)
  integer,allocatable::yc(:,:),truth_c(:,:),labels(:,:),single(:)
  real(dp)::radius,score
  integer::model,n,p,t,m,implicit_query,k,score_flag,i,j,status,at,total
  character(16)::metric,weights
  do
    read(*,*,iostat=status)model,n,p,t,m,implicit_query,k,radius,metric,weights,score_flag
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
    configured=object_metric(metric,2._dp,p)
    score=ieee_value(0._dp,ieee_quiet_nan)
    select case(model)
    case(0)
      kc%metric_object=configured
      kc%metric=metric;kc%weights=weights
      kc%n_neighbors=k
      if(t==1)then
        call kc%fit(x,yc(:,1))
      else
        call kc%fit(x,yc)
      end if
      if(implicit_query/=0)then
        labels=kc%predict_matrix()
        prediction=real(labels,dp);prob=kc%predict_proba_multioutput()
        if(t==1)then
          single=kc%predict()
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kc%score(y=truth_c(:n,1))
          else
            score=kc%score(y=truth_c(:n,:))
          end if
        end if
      else
        labels=kc%predict_matrix(q)
        prediction=real(labels,dp);prob=kc%predict_proba_multioutput(q)
        if(t==1)then
          single=kc%predict(q)
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=kc%score(q,y=truth_c(:m,1))
          else
            score=kc%score(q,y=truth_c(:m,:))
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
      kr%metric_object=configured
      kr%metric=metric;kr%weights=weights
      kr%n_neighbors=k
      if(t==1)then
        call kr%fit(x,yr(:,1))
      else
        call kr%fit(x,yr)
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
      end if
      flat=[real(dp)::];classes=[real(dp)::]
    case(2)
      rc%metric_object=configured
      rc%metric=metric;rc%weights=weights
      rc%radius=radius
      rc%outlier_mode='most_frequent'
      if(t==1)then
        call rc%fit(x,yc(:,1))
      else
        call rc%fit(x,yc)
      end if
      if(implicit_query/=0)then
        labels=rc%predict_matrix()
        prediction=real(labels,dp);prob=rc%predict_proba_multioutput()
        if(t==1)then
          single=rc%predict()
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rc%score(y=truth_c(:n,1))
          else
            score=rc%score(y=truth_c(:n,:))
          end if
        end if
      else
        labels=rc%predict_matrix(q)
        prediction=real(labels,dp);prob=rc%predict_proba_multioutput(q)
        if(t==1)then
          single=rc%predict(q)
          vector=real(single,dp)
        else
          vector=reshape(transpose(prediction),[size(prediction)])
        end if
        if(score_flag/=0)then
          if(t==1)then
            score=rc%score(q,y=truth_c(:m,1))
          else
            score=rc%score(q,y=truth_c(:m,:))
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
      rr%metric_object=configured
      rr%metric=metric;rr%weights=weights
      rr%radius=radius
      if(t==1)then
        call rr%fit(x,yr(:,1))
      else
        call rr%fit(x,yr)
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
      end if
      flat=[real(dp)::];classes=[real(dp)::]
    end select
    write(*,'(*(i0,1x))')shape(prediction)
    write(*,'(*(es26.17e3,1x))')transpose(prediction)
    write(*,'(*(es26.17e3,1x))')vector
    write(*,'(*(es26.17e3,1x))')classes
    write(*,'(*(es26.17e3,1x))')flat
    write(*,'(*(es26.17e3,1x))')score
    deallocate(x,q,yr,yc,truth_r,truth_c)
  end do
contains

  function object_metric(name,power,features)result(value)
    character(*),intent(in)::name
    real(dp),intent(in)::power
    integer,intent(in)::features
    type(distance_metric)::value
    real(dp)::variance(features),precision(features,features),weights(features)
    integer::j
    variance=[(1._dp+.25_dp*j,j=1,features)];weights=[(.25_dp+.5_dp*j,j=1,features)]
    precision=0
    do j=1,features;precision(j,j)=1/variance(j);end do
    if(features>1)then
      precision(1,2)=.05_dp;precision(2,1)=.05_dp
    end if
    select case(name)
    case('seuclidean');value=get_metric(name,v=variance)
    case('mahalanobis');value=get_metric(name,vi=precision)
    case('minkowski');value=get_metric(name,p=power,w=weights)
    case('pyfunc');value=get_metric(callback_l1)
    case('asymmetric');value=get_metric(callback_asymmetric)
    case('negative');value=get_metric(callback_negative)
    case default;value=get_metric(name)
    end select
  end function
  function callback_l1(left,right)result(value)
    real(dp),intent(in)::left(:),right(:)
    real(dp)::value
    value=sum(abs(left-right))
  end function
  function callback_asymmetric(left,right)result(value)
    real(dp),intent(in)::left(:),right(:)
    real(dp)::value
    value=left(1)+2*right(1)
  end function
  function callback_negative(left,right)result(value)
    real(dp),intent(in)::left(:),right(:)
    real(dp)::value
    value=-2
  end function
end program
